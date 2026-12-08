# 接口与数据契约规范

## 1. 标准计量单位与传感器三态定义

### 1.1 支持的输入量纲

| 物理量 | 支持单位 | 规范输出单位 | 换算说明 |
|---|---|---|---|
| 压力 / 压降 | `kPa`, `bar`, `mbar`, `psi`, `Pa`, `mmH2O` | `kPa` | 采用高精度十进制系数换算，`1 bar = 100 kPa`，`1 psi = 6.894757293168 kPa` |
| 瞬时流量 | `m3/h`, `Nm3/h`, `L/min`, `cfh` | `m3/h` | `1 L/min = 0.06 m3/h`，`1 cfh = 0.028316846592 m3/h` |

### 1.2 传感器观测状态（`MeterObservationState`）

- `observed`：有效物理读数，纳入压降基线、漂移监测与风险评估。
- `missing_not_measured`：报文缺失、字段为空、通信丢包或检修停采，不参与数值统计，保留缺测计数。
- `sensor_stuck_sentinel`：命中已知故障哨兵值（如 `-999`、`9999`、`65535`、`NaN`/`Inf`）、超出管网物理量程，或连续多帧在不同时间戳下读数完全僵死而流量存在波动；隔离上报并触发工况预警。

## 2. 核心持久化表结构（SQLite WAL）

数据库文件默认位于 `<DATA_DIR>/gas_grid_pressure.sqlite3`，开启 `journal_mode=WAL` 与外键约束：

- `segment_policies`：管段当前生效策略表（主键 `segment_id`，含 `active_version`、`epoch_token`、`season_tag`、`nominal_pressure_kpa`、`pressure_span_kpa`、`leak_logit_scale`、`leak_logit_shift`、`ood_distance_limit`、`drift_warn_limit`、`drift_critical_limit`、`dispatch_threshold`、`urgent_threshold`、`miss_leak_cost`、`false_dispatch_cost`）。
- `policy_version_history`：不可变策略版本快照，支持按 `expected_version` 乐观锁更新以及回滚至任意历史版本。
- `baseline_cache_epochs`：缓存失效纪元审计记录，记录切版、回滚或误报撤回引起的纪元递进。
- `sample_audit_log`：标准化读数留痕表，记录 `reading_id`、`segment_id`、`district_id`、`event_time_ms`、`arrival_time_ms`、`pressure_drop_kpa`、`flow_m3h`、`meter_state`、`withdrawn`、`withdrawn_reason`。
- `dispatch_ledger`：巡检派单幂等台账（主键 `idempotency_key`，唯一索引 `ticket_id`），保存版本、纪元、动作码、校准概率、漂移指数、越界标记及完整决策快照 JSON。

## 3. CLI 子命令契约

统一入口：`python3 -m gas_grid_pressure.cli <subcommand> [options]`

| 子命令 | 常用参数 | 行为与输出 |
|---|---|---|
| `demo` | `--data-dir PATH` | 模拟多单位管段遥测接入、换季调压切版、版本回滚、误报样本撤回及巡检派单，输出含 `"ok": true` 的 JSON 报告 |
| `bench` | `--items N` `--data-dir PATH` | 批量压测全链路吞吐、P95 延迟（ms）与 `tracemalloc` 峰值内存（KiB），输出含 `"ok": true` 的 JSON 指标 |
| `fuzz` | `--seed S` `--iterations K` `--data-dir PATH` | 执行随机分块、乱序重排、量纲换算、极端分值、零方差与样本撤回一致性校验，输出含 `"ok": true` 的 JSON 摘要 |
| `serve` | `--host HOST` `--port PORT` `--data-dir PATH` | 启动标准库 `ThreadingHTTPServer` HTTP API 服务 |

## 4. HTTP API 契约

所有 JSON 响应均设置 `Content-Type: application/json; charset=utf-8`。

| 方法与路径 | 说明 | 关键请求/响应字段 |
|---|---|---|
| `GET /healthz` | 存活与 SQLite WAL 探活 | `{"ok": true, "status": "healthy", "wal_mode": "wal", "segment_count": N}` |
| `GET /routes` | 列出当前服务支持的全部端点 | `{"ok": true, "routes": [...]}` |
| `POST /api/v1/ingest` | 接入单条或批量管网传感器读数并返回评估与派单结果 | 请求含 `segment_id`、`readings`（每条含压力、单位、流量、时间戳与片区信息）；返回版本、校准概率、漂移状态与工单结论 |
| `GET /api/v1/policies/<segment_id>` | 查询管段当前生效策略与纪元信息 | 返回 `policy` 及 `history_versions` |
| `POST /api/v1/policies/<segment_id>` | 按乐观锁 `expected_version` 发布新策略版本 | 版本冲突返回 HTTP `409` |
| `POST /api/v1/policies/<segment_id>/rollback` | 将管段策略回滚至 `target_version` 并刷新失效纪元 | 请求含 `expected_version`、`target_version`、`reason` |
| `POST /api/v1/samples/withdraw` | 撤回已入库误报样本并重算受影响管段状态 | 请求含 `reading_ids`、`segment_id`、`reason`；返回新 `epoch_token` 与重算结果 |
| `GET /api/v1/dispatches` | 查询巡检派单台账（支持 `?segment_id=...&limit=...`） | 返回 `items` 列表与总数 |

## 5. 错误码约定

- `400 Bad Request`：JSON 解析失败、缺少必填字段或参数非法。
- `404 Not Found`：未知路由、管段策略或目标回滚版本不存在。
- `409 Conflict`：策略更新/回滚的乐观锁版本冲突，或跨模块评估版本不一致。
- `500 Internal Server Error`：未预期内部故障（响应返回结构化 `{"ok": false, "error": ...}`）。
