# docs/README — NitroGen doc index (canonical map, 2026-11-01)

Cập nhật: 2026-11-01 · HEAD 6cf1bfd (main). Bảo trì: Hermes cập nhật mỗi lần merge docs lớn.

## Canonical (giữ ở root, hoàn toàn nhất quán hiện tại)
| File | Vai trò |
|---|---|
| `docs/architecture_audit_20261101.md` | Baseline VERIFIED (graph CRG + security + perf) |
| `docs/gpt_consult_upgrade_loop_20261101.md` | Pipeline G1/G2 + metrics + FSM stage signals + Auto-Park spec |
| `docs/gpt_consult_consistency_20261101.md` | Chính sách dọn dẹp + chuẩn state-board task + T-109/110 thu data |
| `docs/roadmap_hybrid_football_ai_20261101.md` | Lộ trình ABCтием GRU-BC/tactical/id-mapping T-105..T-118 |

## Superseded (historical, KHÔNG dùng để ra quyết định — chỉ tham khảo lịch sử)
| File | Thay thế bằng |
|---|---|
| `archive/SUPERSEDED_AOE_NITROGEN.md` | `roadmap_hybrid_football_ai_20261101.md` |
| `archive/SUPERSEDED_FC_INTELLIGENCE_ROADMAP.md` | `roadmap_hybrid_football_ai_20261101.md` |
| `archive/SUPERSEDED_gpt_consult_t1r6_fresh45_plan.md` | rounds v4 (radar-log on) + `gpt_consult_upgrade_loop` |
| `archive/SUPERSEDED_gpt_consult_arch_20261101.md` | `gpt_consult_upgrade_loop` + `roadmap_hybrid` (T-105..T-110 mapping đã đổi) |

## State-board chuẩn (theo GPT consistency ruling)
- TASKS.json = **single source of truth** cho id/status/dependency (id bất biến).
- Dashboard hiển thị: OPEN (todo/in_progress/blocked) + last-3-done.
- `in_progress` ≠ `RUNNING` — RUNNING chỉ khi process sống + heartbeat hạn; stale → STALLED/UNKNOWN.
- G2: thiếu metric bắt buộc → `NOT_MEASURED` + `data_completeness=INCOMPLETE`, không auto-fail; KHÔNG PASS khi metric chính không đo được.

## Phân loại hiện tại TASKS (đerung v2)
- done: T-101, T-105, T-106, T-107
- in_progress: T-104 (45-trial L3)
- blocked: T-102 (OWNER_HOLD, Sếp giữ HOLD), T-103 (RIGHTS_UNVERIFIED, decode BLOCKED theo legal)
- todo: T-108 (Auto-Park), T-109, T-110 (hybrid roadmap), T-113, T-114

## Evidence & provenance (ший giữ mọi section — không archive)
- `out/fc/bot_round_*/` — episode + radar data (v1..v4 rounds).
- `out/consult/` — mission records + rights review (RIGHTS evidence).
- `agent/DECISIONS.md` — D-1..D-47 map.
- Worktrees T-101/T-104/T-105/T-106/T-107 — merged branches, được phép giữ (nếu cần space: `git worktree remove` chỉ sau khi branch đã merge).
