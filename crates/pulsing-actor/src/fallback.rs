//! Non-Unix fallback for probing's mmap-backed observability exports.
//!
//! Core actor, membership, metrics and tracing behavior remains in the normal
//! modules. These hooks only disable the external memtable export on platforms
//! where probing-memtable's Unix fd/shm/signal APIs are unavailable.

use crate::actor::{ActorId, NodeId, StopReason};
use crate::cluster::NodeStatus;
use futures::future::BoxFuture;
use opentelemetry_sdk::export::trace::{ExportResult, SpanData, SpanExporter};
use std::collections::HashMap;
use std::net::SocketAddr;

pub(crate) fn init_actor_memtable() {}

pub(crate) fn write_actor_spawned(
    _name: &str,
    _actor_id: ActorId,
    _node_id: NodeId,
    _metadata: &HashMap<String, String>,
) {
}

pub(crate) fn write_actor_stopped(
    _name: &str,
    _actor_id: ActorId,
    _node_id: NodeId,
    _reason: &StopReason,
) {
}

pub(crate) fn init_members_memtable() {}

pub(crate) fn upsert_member(
    _node_id: NodeId,
    _addr: SocketAddr,
    _new_status: NodeStatus,
    _epoch: u64,
) {
}

pub(crate) fn remove_member(_node_id: NodeId) {}

pub(crate) fn init_metrics_memtable() {}

pub(crate) fn write_metrics_snapshot(
    _ts_unix_micros: u64,
    _node_id: &str,
    _actors_count: u64,
    _messages_total: u64,
    _actors_created: u64,
    _actors_stopped: u64,
    _uptime_secs: u64,
) {
}

pub(crate) fn init_span_memtable() {}

#[derive(Debug)]
pub(crate) struct InMemorySpanExporter;

impl SpanExporter for InMemorySpanExporter {
    fn export(&mut self, _batch: Vec<SpanData>) -> BoxFuture<'static, ExportResult> {
        Box::pin(std::future::ready(Ok(())))
    }

    fn shutdown(&mut self) {}
}

#[cfg(all(test, not(unix)))]
mod tests {
    use super::*;

    #[test]
    fn fallback_hooks_preserve_core_control_flow() {
        init_actor_memtable();
        init_members_memtable();
        init_metrics_memtable();
        init_span_memtable();
    }
}
