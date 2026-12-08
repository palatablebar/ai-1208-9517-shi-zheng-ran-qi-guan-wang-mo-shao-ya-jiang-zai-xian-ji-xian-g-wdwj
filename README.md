> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 市政燃气管网末梢压降在线基线估计与量纲混杂防护（`gas_grid_pressure`）

面向市政中低压燃气管网调压箱与末梢压力/流量监测点的在线基线估计、量纲统一与巡检派单裁决服务。系统仅依赖 Python 3.11 标准库，内置 SQLite WAL 持久化台账、命令行压测与故障探测工具及 HTTP 服务接口。

## 核心职责

- **多表具接入与量纲统一（`meter_telemetry_intake`）**：兼容 `kPa`、`bar`、`mbar`、`psi`、`Pa`、`mmH2O` 压力单位与 `m3/h`、`Nm3/h`、`L/min`、`cfh` 流量单位，按事件时间与到达时间解耦处理乱序报文，明确区分真实观测、未采集空洞与死表哨兵值。
- **在线基线统计（`pressure_online_stats`）**：单趟维护各管段压降均值、离散度、极值与压力-流量耦合关系，支持分片归并与昼夜平滑基线更新，在恒定读数或高基准偏置下维持数值精度。
- **尺度归一与瞬态抑制（`unit_invariant_scaler`）**：按管段绑定当前生效调压参数版本，对输入单位换算及线性平移缩放保持标准化输出一致，并对调压阀切换瞬态毛刺进行稳健限幅。
- **片区偏置与低样本支管收缩（`district_bias_adjuster`）**：修正老旧灰口铸铁片区低回传覆盖率造成的抽样偏差，对小样本末梢支管实施层级平滑收缩。
- **漏气风险概率校准与工况越界拦截（`leak_prob_calibrator`）**：在极端输入分值下输出稳定的漏气概率估计，对脱离常规运行包络线的异常工况触发越界标记并抑制高置信误判。
- **昼夜压降漂移监控（`pressure_drift_watch`）**：按事件时间维护参考窗与活跃窗，在空窗、样本不足或零波动退化场景下平稳输出状态分级。
- **巡检风险裁决（`dispatch_risk_arbiter`）**：权衡漏报漏气风险与误派抢修工单成本，校验跨模块版本一致性，并按幂等键写入可回溯巡检工单台账。
- **管段基线版本与台账存储（`grid_baseline_sqlite`）**：基于 SQLite WAL 维护管段基准参数历史、乐观锁切换/回滚、缓存失效纪元、样本误报撤回日志与巡检工单台账。

## 快速开始

### 1. 运行测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 命令行子命令

```bash
# 端到端业务演练（含多量纲接入、换季调压切版、样本撤回与巡检派单）
PYTHONPATH=src python3 -m gas_grid_pressure.cli demo

# 吞吐、P95 时延与峰值内存基准测试
PYTHONPATH=src python3 -m gas_grid_pressure.cli bench --items 600

# 随机切分、单位等价、极端数值与故障重放探测
PYTHONPATH=src python3 -m gas_grid_pressure.cli fuzz --seed 42 --iterations 40

# 启动 HTTP 服务（默认端口 8000）
PYTHONPATH=src python3 -m gas_grid_pressure.cli serve --host 0.0.0.0 --port 8000
```

所有命令默认将运行期 SQLite 数据写入 `DATA_DIR`（未设置时写入系统临时目录下的 `gas_grid_pressure`），不修改源码目录。

### 3. Docker Compose 启动

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18346/healthz
curl -s http://127.0.0.1:18346/routes
```

## 目录结构

```text
├── config/defaults.json              # 默认调压基线与运行参数
├── docs/
│   ├── DESIGN.md                     # 系统架构、模块依赖与运行不变性说明
│   └── SPEC.md                       # 数据契约、CLI 契约与 HTTP API 规范
├── src/gas_grid_pressure/
│   ├── coordinator.py                # 端到端编排器
│   ├── cli.py                        # demo / bench / fuzz / serve 命令行入口
│   ├── http_api.py                   # 标准库多线程 HTTP 服务
│   ├── grid_baseline_sqlite/         # SQLite WAL 版本表、回滚与工单台账
│   ├── meter_telemetry_intake/       # 异构量纲接入、乱序整理与三态识别
│   ├── pressure_online_stats/        # 在线压降矩统计与分片归并
│   ├── unit_invariant_scaler/        # 管段尺度归一与瞬态抑制
│   ├── district_bias_adjuster/       # 片区覆盖偏置修正与末梢支管收缩
│   ├── leak_prob_calibrator/         # 风险概率校准与分布外工况标记
│   ├── pressure_drift_watch/         # 昼夜滑窗漂移监测与退化保护
│   └── dispatch_risk_arbiter/        # 漏气漏报与误派成本风险裁决
└── tests/                            # 分模块独立单元测试与 CLI/HTTP 集成测试
```
