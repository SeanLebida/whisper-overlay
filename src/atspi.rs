//! AT-SPI2 accessibility observer over D-Bus for reading focused editable text fields
//! across GTK, Qt, Gecko (Zen/Firefox), Electron (Logseq, Grok Bot, Antigravity/VS Code),
//! and LibreOffice without injecting keys or touching the clipboard.

use futures_util::StreamExt;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use zbus::zvariant::{OwnedValue, Value};

/// AT-SPI2 `AtspiStateType` bit indices (verified against at-spi2-core 2.62).
const STATE_ACTIVE: u32 = 1;
const STATE_EDITABLE: u32 = 7;
const STATE_FOCUSED: u32 = 12;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FocusedTarget {
    pub(crate) bus_name: String,
    pub(crate) object_path: String,
    pub(crate) observed_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TargetRead {
    Text { text: String, focused: bool },
    Secret,
    NotEditable,
    Unavailable,
}

pub(crate) struct AtspiTracker {
    conn: zbus::Connection,
    last_focused: Arc<Mutex<Option<FocusedTarget>>>,
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn has_state(states: &[u32], state_bit: u32) -> bool {
    let word = (state_bit / 32) as usize;
    let bit = state_bit % 32;
    states
        .get(word)
        .is_some_and(|bits| (bits & (1u32 << bit)) != 0)
}

impl AtspiTracker {
    /// Connects to the AT-SPI2 accessibility bus and spawns a lightweight
    /// `object:state-changed:focused` listener. Returns `None` if AT-SPI is unavailable.
    pub(crate) async fn connect() -> Option<Arc<Self>> {
        let session = zbus::Connection::session().await.ok()?;
        // Best-effort: tell the a11y bus that accessibility is enabled so toolkits
        // expose their trees. Never enables a screen reader.
        let _ = session
            .call_method(
                Some("org.a11y.Bus"),
                "/org/a11y/bus",
                Some("org.freedesktop.DBus.Properties"),
                "Set",
                &("org.a11y.Status", "IsEnabled", Value::Bool(true)),
            )
            .await;

        let reply = session
            .call_method(
                Some("org.a11y.Bus"),
                "/org/a11y/bus",
                Some("org.a11y.Bus"),
                "GetAddress",
                &(),
            )
            .await
            .ok()?;
        let addr: String = reply.body().deserialize().ok()?;
        if addr.trim().is_empty() {
            return None;
        }

        let conn = zbus::connection::Builder::address(addr.as_str())
            .ok()?
            .build()
            .await
            .ok()?;

        // Register for focus-change events with the AT-SPI registry and D-Bus daemon.
        // at-spi2-core 2.50+ uses RegisterEvent(s, as, s); fall back to legacy 1-arg (s).
        let reg_ok = conn
            .call_method(
                Some("org.a11y.atspi.Registry"),
                "/org/a11y/atspi/registry",
                Some("org.a11y.atspi.Registry"),
                "RegisterEvent",
                &("object:state-changed:focused", Vec::<&str>::new(), ""),
            )
            .await
            .is_ok();
        if !reg_ok {
            if let Err(err) = conn
                .call_method(
                    Some("org.a11y.atspi.Registry"),
                    "/org/a11y/atspi/registry",
                    Some("org.a11y.atspi.Registry"),
                    "RegisterEvent",
                    &("object:state-changed:focused",),
                )
                .await
            {
                eprintln!("lesson watcher: AT-SPI RegisterEvent failed: {err}");
            }
        }
        let _ = conn
            .call_method(
                Some("org.freedesktop.DBus"),
                "/org/freedesktop/DBus",
                Some("org.freedesktop.DBus"),
                "AddMatch",
                &("type='signal',interface='org.a11y.atspi.Event.Object',member='StateChanged'",),
            )
            .await;

        let last_focused = Arc::new(Mutex::new(None));
        let tracker = Arc::new(Self {
            conn: conn.clone(),
            last_focused: Arc::clone(&last_focused),
        });

        let stream_conn = conn;
        crate::runtime().spawn(async move {
            let mut stream = zbus::MessageStream::from(&stream_conn);
            while let Some(msg) = stream.next().await {
                let Ok(msg) = msg else { continue };
                let header = msg.header();
                if header.interface().map(|i| i.as_str())
                    != Some("org.a11y.atspi.Event.Object")
                    || header.member().map(|m| m.as_str()) != Some("StateChanged")
                {
                    continue;
                }
                let Ok((detail, detail1, _detail2, _any, _props)) =
                    msg.body()
                        .deserialize::<(String, i32, i32, OwnedValue, std::collections::HashMap<String, OwnedValue>)>()
                else {
                    continue;
                };
                if detail == "focused" && detail1 == 1 {
                    if let (Some(sender), Some(path)) = (header.sender(), header.path()) {
                        let target = FocusedTarget {
                            bus_name: sender.to_string(),
                            object_path: path.to_string(),
                            observed_ms: now_ms(),
                        };
                        let mut slot = last_focused
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner());
                        *slot = Some(target);
                    }
                }
            }
        });

        Some(tracker)
    }

    pub(crate) fn last_focused(&self) -> Option<FocusedTarget> {
        self.last_focused
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Returns the currently focused editable target, checking `last_focused` first
    /// and falling back to a bounded AT-SPI desktop scan if needed.
    pub(crate) async fn active_editable_target_with_reason(
        &self,
    ) -> (Option<(FocusedTarget, TargetRead)>, &'static str) {
        let mut last_reason = "no-focus-event";
        if let Some(target) = self.last_focused() {
            match self.read_target(&target).await {
                TargetRead::Text { text, focused: true } => {
                    return (
                        Some((target, TargetRead::Text { text, focused: true })),
                        "focused-event",
                    );
                }
                TargetRead::Secret => {
                    return (Some((target, TargetRead::Secret)), "secret-field");
                }
                TargetRead::Text { focused: false, .. } => {
                    last_reason = "last-target-blurred";
                }
                TargetRead::NotEditable => {
                    last_reason = "last-target-not-editable";
                }
                TargetRead::Unavailable => {
                    last_reason = "last-target-unavailable";
                }
            }
        }
        let discovered = match tokio::time::timeout(
            Duration::from_millis(800),
            self.discover_focused_editable(),
        )
        .await
        {
            Ok(Some(t)) => t,
            Ok(None) => return (None, last_reason),
            Err(_) => return (None, "discovery-timeout"),
        };
        let read = self.read_target(&discovered).await;
        match read {
            TargetRead::Text { .. } => (Some((discovered, read)), "discovered"),
            TargetRead::Secret => (Some((discovered, read)), "secret-field"),
            TargetRead::NotEditable => (None, "discovered-not-editable"),
            TargetRead::Unavailable => (None, "discovered-unavailable"),
        }
    }

    #[allow(dead_code)]
    pub(crate) async fn active_editable_target(&self) -> Option<(FocusedTarget, TargetRead)> {
        self.active_editable_target_with_reason().await.0
    }

    pub(crate) async fn read_target(&self, target: &FocusedTarget) -> TargetRead {
        let role = match self
            .conn
            .call_method(
                Some(target.bus_name.as_str()),
                target.object_path.as_str(),
                Some("org.a11y.atspi.Accessible"),
                "GetRole",
                &(),
            )
            .await
        {
            Ok(reply) => reply.body().deserialize::<u32>().unwrap_or(0),
            Err(_) => return TargetRead::Unavailable,
        };

        let role_name = self
            .conn
            .call_method(
                Some(target.bus_name.as_str()),
                target.object_path.as_str(),
                Some("org.a11y.atspi.Accessible"),
                "GetRoleName",
                &(),
            )
            .await
            .ok()
            .and_then(|r| r.body().deserialize::<String>().ok())
            .unwrap_or_default();

        let name = self
            .conn
            .call_method(
                Some(target.bus_name.as_str()),
                target.object_path.as_str(),
                Some("org.freedesktop.DBus.Properties"),
                "Get",
                &("org.a11y.atspi.Accessible", "Name"),
            )
            .await
            .ok()
            .and_then(|r| r.body().deserialize::<OwnedValue>().ok())
            .and_then(|v| String::try_from(v).ok())
            .unwrap_or_default();

        if crate::capture::is_secret_field(role, &role_name, &name) {
            return TargetRead::Secret;
        }

        let states = match self
            .conn
            .call_method(
                Some(target.bus_name.as_str()),
                target.object_path.as_str(),
                Some("org.a11y.atspi.Accessible"),
                "GetState",
                &(),
            )
            .await
        {
            Ok(reply) => reply.body().deserialize::<Vec<u32>>().unwrap_or_default(),
            Err(_) => return TargetRead::Unavailable,
        };

        if !has_state(&states, STATE_EDITABLE) {
            return TargetRead::NotEditable;
        }
        let focused = has_state(&states, STATE_FOCUSED);

        let char_count = self
            .conn
            .call_method(
                Some(target.bus_name.as_str()),
                target.object_path.as_str(),
                Some("org.freedesktop.DBus.Properties"),
                "Get",
                &("org.a11y.atspi.Text", "CharacterCount"),
            )
            .await
            .ok()
            .and_then(|r| r.body().deserialize::<OwnedValue>().ok())
            .and_then(|v| i32::try_from(v).ok())
            .unwrap_or(0)
            .clamp(0, 16_384);

        let text = if char_count > 0 {
            match self
                .conn
                .call_method(
                    Some(target.bus_name.as_str()),
                    target.object_path.as_str(),
                    Some("org.a11y.atspi.Text"),
                    "GetText",
                    &(0i32, char_count),
                )
                .await
            {
                Ok(reply) => reply.body().deserialize::<String>().unwrap_or_default(),
                Err(_) => return TargetRead::Unavailable,
            }
        } else {
            match self
                .conn
                .call_method(
                    Some(target.bus_name.as_str()),
                    target.object_path.as_str(),
                    Some("org.a11y.atspi.Text"),
                    "GetText",
                    &(0i32, -1i32),
                )
                .await
            {
                Ok(reply) => reply
                    .body()
                    .deserialize::<String>()
                    .unwrap_or_default()
                    .chars()
                    .take(16_384)
                    .collect(),
                Err(_) => String::new(),
            }
        };

        TargetRead::Text { text, focused }
    }

    async fn discover_focused_editable(&self) -> Option<FocusedTarget> {
        let mut stack: Vec<(String, String, usize)> = vec![(
            "org.a11y.atspi.Registry".to_string(),
            "/org/a11y/atspi/accessible/root".to_string(),
            0,
        )];
        let mut visited = 0usize;
        const MAX_NODES: usize = 2500;
        const MAX_DEPTH: usize = 32;

        while let Some((bus, path, depth)) = stack.pop() {
            if visited >= MAX_NODES {
                break;
            }
            visited += 1;

            if depth > 1 {
                if let Ok(reply) = self
                    .conn
                    .call_method(
                        Some(bus.as_str()),
                        path.as_str(),
                        Some("org.a11y.atspi.Accessible"),
                        "GetState",
                        &(),
                    )
                    .await
                {
                    if let Ok(states) = reply.body().deserialize::<Vec<u32>>() {
                        if has_state(&states, STATE_FOCUSED) && has_state(&states, STATE_EDITABLE) {
                            let target = FocusedTarget {
                                bus_name: bus,
                                object_path: path,
                                observed_ms: now_ms(),
                            };
                            let mut slot = self
                                .last_focused
                                .lock()
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            *slot = Some(target.clone());
                            return Some(target);
                        }
                        if depth == 2 && !has_state(&states, STATE_ACTIVE) {
                            continue;
                        }
                    }
                }
            }

            if depth >= MAX_DEPTH {
                continue;
            }

            let count = self
                .conn
                .call_method(
                    Some(bus.as_str()),
                    path.as_str(),
                    Some("org.freedesktop.DBus.Properties"),
                    "Get",
                    &("org.a11y.atspi.Accessible", "ChildCount"),
                )
                .await
                .ok()
                .and_then(|r| r.body().deserialize::<OwnedValue>().ok())
                .and_then(|v| i32::try_from(v).ok())
                .unwrap_or(0)
                .clamp(0, 32);

            for idx in 0..count {
                if let Ok(reply) = self
                    .conn
                    .call_method(
                        Some(bus.as_str()),
                        path.as_str(),
                        Some("org.a11y.atspi.Accessible"),
                        "GetChildAtIndex",
                        &(idx,),
                    )
                    .await
                {
                    if let Ok((child_bus, child_path)) =
                        reply.body().deserialize::<(String, zbus::zvariant::OwnedObjectPath)>()
                    {
                        if !child_bus.is_empty() && child_path.as_str() != "/org/a11y/atspi/null" {
                            stack.push((child_bus, child_path.to_string(), depth + 1));
                        }
                    }
                }
            }
        }
        None
    }
}

