#!/usr/bin/env python3
"""RunPod GraphQL lifecycle manager for the R6-53M ($119) multi-stage training campaign.

Reads RUNPOD_API_KEY strictly from environment or ~/.secrets/runpod-api-key (never hardcoded).
Supports: status, launch, wait-ssh, delete (with 404 confirmation).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

API_URL = "https://api.runpod.io/graphql"
GPU_IDS = {
    "H200": "NVIDIA H200",
    "B200": "NVIDIA B200",
    "B300": "NVIDIA B300 SXM6 AC",
    "PRO6000": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
}


def _get_api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if key:
        return key
    sec = Path.home() / ".secrets" / "runpod-api-key"
    if sec.is_file():
        return sec.read_text(encoding="utf-8").strip()
    raise SystemExit("RUNPOD_API_KEY env var or ~/.secrets/runpod-api-key is required")


def gql(query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
    key = _get_api_key()
    payload: dict[str, Any] = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "dsv41-r6-campaign/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("errors"):
        raise RuntimeError(f"RunPod GraphQL error: {json.dumps(data['errors'])}")
    return data["data"]


def cmd_status(_args: argparse.Namespace) -> int:
    data = gql(
        """
        {
          myself {
            clientBalance
            currentSpendPerHr
            pods {
              id name desiredStatus costPerHr
              machine { gpuDisplayName }
              runtime {
                uptimeInSeconds
                ports { ip isIpPublic privatePort publicPort type }
              }
            }
          }
        }
        """
    )
    print(json.dumps(data["myself"], indent=2))
    return 0


def cmd_launch(args: argparse.Namespace) -> int:
    gpu_type_id = GPU_IDS.get(args.gpu.upper(), args.gpu)
    pub_key = ""
    if args.ssh_pubkey and Path(args.ssh_pubkey).expanduser().is_file():
        pub_key = Path(args.ssh_pubkey).expanduser().read_text(encoding="utf-8").strip()

    env_list = []
    if pub_key:
        env_list.append({"key": "PUBLIC_KEY", "value": pub_key})
    hf_tok = os.environ.get("HF_TOKEN", "").strip()
    if not hf_tok:
        hf_p = Path.home() / ".cache" / "huggingface" / "token"
        if hf_p.is_file():
            hf_tok = hf_p.read_text(encoding="utf-8").strip()
    if hf_tok:
        env_list.append({"key": "HF_TOKEN", "value": hf_tok})

    mutation = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        desiredStatus
        costPerHr
        machine { gpuDisplayName }
      }
    }
    """
    pod_input: dict[str, Any] = {
        "cloudType": args.cloud_type,
        "gpuCount": 1,
        "volumeInGb": int(args.volume_gb),
        "containerDiskInGb": int(args.container_gb),
        "minVcpuCount": int(args.min_vcpu),
        "minMemoryInGb": int(args.min_ram_gb),
        "gpuTypeId": gpu_type_id,
        "name": args.name,
        "imageName": args.image,
        "ports": "22/tcp",
        "volumeMountPath": "/workspace",
        "env": env_list,
    }
    res = gql(mutation, {"input": pod_input})
    pod = res["podFindAndDeployOnDemand"]
    print(json.dumps(pod, indent=2))
    return 0


def cmd_wait_ssh(args: argparse.Namespace) -> int:
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.timeout:
        data = gql(
            """
            query($id: String!) {
              pod(input: { podId: $id }) {
                id desiredStatus costPerHr
                runtime {
                  uptimeInSeconds
                  ports { ip isIpPublic privatePort publicPort type }
                }
              }
            }
            """,
            {"id": args.pod_id},
        )
        pod = data.get("pod") or {}
        rt = pod.get("runtime") or {}
        ports = rt.get("ports") or []
        for p in ports:
            if p.get("privatePort") == 22 and p.get("isIpPublic") and p.get("ip") and p.get("publicPort"):
                out = {
                    "pod_id": args.pod_id,
                    "ip": p["ip"],
                    "port": p["publicPort"],
                    "cost_per_hr": pod.get("costPerHr"),
                    "ssh": f"ssh -o StrictHostKeyChecking=no -p {p['publicPort']} root@{p['ip']}",
                }
                print(json.dumps(out, indent=2))
                return 0
        time.sleep(5)
    raise SystemExit(f"Timed out waiting for SSH on pod {args.pod_id}")


def cmd_delete(args: argparse.Namespace) -> int:
    gql(
        """
        mutation($id: String!) {
          podTerminate(input: { podId: $id })
        }
        """,
        {"id": args.pod_id},
    )
    # Confirm pod is completely gone
    for _ in range(12):
        data = gql(
            """
            query($id: String!) {
              pod(input: { podId: $id }) { id desiredStatus }
            }
            """,
            {"id": args.pod_id},
        )
        if data.get("pod") is None:
            print(json.dumps({"pod_id": args.pod_id, "deleted": True, "confirmed": "GET_NULL"}))
            return 0
        time.sleep(3)
    raise SystemExit(f"Pod {args.pod_id} still returned after terminate")


def main() -> int:
    ap = argparse.ArgumentParser(description="RunPod campaign manager for R6-53M.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status")

    p_l = sub.add_parser("launch")
    p_l.add_argument("--gpu", default="H200", help="H200 | B200 | B300 | PRO6000 or raw gpuTypeId")
    p_l.add_argument("--cloud-type", default="COMMUNITY", choices=("COMMUNITY", "SECURE", "ALL"))
    p_l.add_argument("--name", default="r6-53m-stage1")
    p_l.add_argument("--image", default="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04")
    p_l.add_argument("--volume-gb", type=int, default=450)
    p_l.add_argument("--container-gb", type=int, default=80)
    p_l.add_argument("--min-vcpu", type=int, default=16)
    p_l.add_argument("--min-ram-gb", type=int, default=175)
    p_l.add_argument("--ssh-pubkey", default="~/.ssh/id_ed25519.pub")

    p_w = sub.add_parser("wait-ssh")
    p_w.add_argument("--pod-id", required=True)
    p_w.add_argument("--timeout", type=int, default=600)

    p_d = sub.add_parser("delete")
    p_d.add_argument("--pod-id", required=True)

    args = ap.parse_args()
    if args.cmd == "status":
        return cmd_status(args)
    if args.cmd == "launch":
        return cmd_launch(args)
    if args.cmd == "wait-ssh":
        return cmd_wait_ssh(args)
    if args.cmd == "delete":
        return cmd_delete(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
