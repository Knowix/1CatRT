// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — CPU-only tests for the addresses Stage 0's PP and PD listeners bind.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, TcpListener, TcpStream};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::{Duration, Instant};

use onecat_ops::DeviceInfo;
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use serde_json::json;

use super::coordinator::PpCoordinator;
use super::pd_ctrl::PdClusterTransport;
use super::wire::write_frame;

const LOOPBACK: IpAddr = IpAddr::V4(Ipv4Addr::LOCALHOST);
const WILDCARD: IpAddr = IpAddr::V4(Ipv4Addr::UNSPECIFIED);

/// Holds `127.0.0.2:port`. While it is held, `0.0.0.0:port` cannot be bound but `127.0.0.1:port`
/// and `[::1]:port` can, so a bind shows whether a listener is on loopback only.
/// `port + 1` (the PD sideband port) was free when this returned.
fn hold_port() -> (TcpListener, u16) {
    for _ in 0..100 {
        let held = TcpListener::bind("127.0.0.2:0").unwrap();
        let port = held.local_addr().unwrap().port();
        if port < u16::MAX && TcpListener::bind((WILDCARD, port + 1)).is_ok() {
            return (held, port);
        }
    }
    panic!("no free port pair");
}

fn has_ipv6_loopback() -> bool {
    TcpListener::bind((Ipv6Addr::LOCALHOST, 0)).is_ok()
}

fn dsv41_plan(config: &EngineConfig) -> (ModelConfig, SM70ExecutionPlan) {
    let model = ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280,
        "hidden_size": 5120,
        "intermediate_size": 12288,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "head_dim": 192,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 1536
    }))
    .unwrap();
    let hw: Vec<DeviceInfo> = (0..4)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 << 30,
            free_vram_bytes: 31 << 30,
            nvlink_peers_mask: 0b1111 & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        })
        .collect();
    let plan = SM70ExecutionPlan::resolve(config, &hw, &model).unwrap();
    (model, plan)
}

/// Runs the real `PpCoordinator::start` and returns its error. Startup cannot finish without
/// GPUs: past the bind it stops at the NCCL id (no `libnccl.so.2`), or, where NCCL is installed,
/// at the invalid hello frame this function sends it.
fn coordinator_start_error(pp_master: String, connect_ip: IpAddr, port: u16) -> String {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let config = EngineConfig {
            tp_size: 4,
            pp_size: 4,
            pp_stage: 0,
            pp_master: Some(pp_master),
            ..EngineConfig::default()
        };
        let (model, plan) = dsv41_plan(&config);
        let res = PpCoordinator::start(&config, &model, &plan);
        let _ = tx.send(res.err().map(|e| format!("{e:#}")));
    });
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(err) => return err.expect("coordinator startup must not succeed without GPUs"),
            Err(RecvTimeoutError::Disconnected) => panic!("coordinator startup panicked"),
            Err(RecvTimeoutError::Timeout) => {
                assert!(Instant::now() < deadline, "coordinator startup hung");
                if let Ok(mut peer) = TcpStream::connect((connect_ip, port)) {
                    let _ = write_frame(&mut peer, u8::MAX, &[]);
                }
            }
        }
    }
}

#[test]
fn coordinator_binds_loopback_for_loopback_masters() {
    let mut hosts = vec![("127.0.0.1", LOOPBACK), ("localhost", LOOPBACK)];
    if has_ipv6_loopback() {
        hosts.push(("[::1]", IpAddr::V6(Ipv6Addr::LOCALHOST)));
    }
    for (host, ip) in hosts {
        let (_held, port) = hold_port();
        let err = coordinator_start_error(format!("{host}:{port}"), ip, port);
        assert!(
            !err.contains("failed to bind"),
            "--pp-master {host}: Stage 0 did not bind loopback only: {err}"
        );
    }
}

#[test]
fn coordinator_binds_all_interfaces_for_other_masters() {
    for host in ["10.0.0.5", "node0"] {
        let (_held, port) = hold_port();
        let err = coordinator_start_error(format!("{host}:{port}"), LOOPBACK, port);
        let want = format!("failed to bind PP master TCP socket 0.0.0.0:{port}");
        assert!(err.contains(&want), "--pp-master {host}: {err}");
    }
}

/// Binds the PD sideband listener for `host` and returns the IP the socket is really on.
fn pd_listener_ip(host: &str) -> anyhow::Result<IpAddr> {
    let (_held, port) = hold_port();
    let listener = PdClusterTransport::bind_listener(Some(&format!("{host}:{port}")))?;
    let addr = listener.local_addr()?;
    assert_eq!(addr.port(), port + 1);
    Ok(addr.ip())
}

#[test]
fn pd_sideband_binds_loopback_for_loopback_masters() {
    assert_eq!(pd_listener_ip("127.0.0.1").unwrap(), LOOPBACK);
    assert_eq!(pd_listener_ip("localhost").unwrap(), LOOPBACK);
    // The workers connect to the address they are given, so Stage 0 must listen on exactly it.
    assert_eq!(
        pd_listener_ip("127.0.0.5").unwrap(),
        IpAddr::V4(Ipv4Addr::new(127, 0, 0, 5))
    );
}

#[test]
fn pd_sideband_binds_ipv6_loopback() {
    match pd_listener_ip("[::1]") {
        Ok(ip) => assert_eq!(ip, IpAddr::V6(Ipv6Addr::LOCALHOST)),
        // Containers often have no `::1`. The bind must then fail, not fall back to `0.0.0.0`.
        Err(e) => {
            assert!(!has_ipv6_loopback(), "{e:#}");
            assert!(format!("{e:#}").contains("[::1]:"), "{e:#}");
        }
    }
}

#[test]
fn pd_sideband_binds_all_interfaces_for_other_masters() {
    for host in ["10.0.0.5", "node0"] {
        assert_eq!(pd_listener_ip(host).unwrap(), WILDCARD, "{host}");
    }
}
