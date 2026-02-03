# 加权投资组合健康监控器 - 开发文档

## 概述

`WeightedPortfolioHealthMonitor` 是一个增强版的投资组合健康监控工具，支持自定义资产权重配置。它通过计算归一化的结构熵（Von Neumann Entropy）来评估投资组合的健康状态。

---

## 数学原理

### 1. 有效资产数 (Effective Number of Assets)

$$N_{eff} = \frac{1}{\sum_{i=1}^{N} w_i^2}$$

- 等权配置时：$N_{eff} = N$
- 集中配置时：$N_{eff} < N$

### 2. 归一化健康熵

$$Health = \frac{H_{actual}}{H_{max}}$$

其中：
- $H_{actual}$ = 相关矩阵特征值分布的香农熵
- $H_{max} = \log_2(5 \times N_{eff})$ = 理论最大熵（使用有效维度）

### 3. 加权相关矩阵

对标准化数据应用权重变换：$X' = X \cdot \sqrt{w}$

效果：高权重资产的特征在 PCA 中占更大能量。

---

## API 参考

### 类初始化

```python
WeightedPortfolioHealthMonitor(
    tickers: List[str],
    weights: Optional[Dict[str, float]] = None,
    window: int = 30
)
```

**参数：**

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `tickers` | List[str] | 必填 | 资产代码列表 |
| `weights` | Dict[str, float] | None | 权重字典，None 表示等权 |
| `window` | int | 30 | 滚动窗口天数 |

### 主要方法

| 方法 | 返回值 | 说明 |
|------|--------|------|
| `run_analysis()` | (DataFrame, dict, list) | 运行完整分析，返回结果/价格/特征 |
| `visualize(results, prices, feats)` | None | 生成可视化图表 |

### 辅助方法

| 方法 | 说明 |
|------|------|
| `_normalize_columns(data)` | Z-score 标准化 |
| `_apply_feature_weights(data)` | 应用 sqrt(权重) 缩放 |
| `calculate_health_score(data, for_portfolio)` | 计算健康熵 |

---

## 使用示例

### 等权配置

```python
monitor = WeightedPortfolioHealthMonitor(
    tickers=['NVDA', 'IAU', 'QQQ']
)
res_df, prices, feats = monitor.run_analysis()
monitor.visualize(res_df, prices, feats)
```

### 自定义权重

```python
monitor = WeightedPortfolioHealthMonitor(
    tickers=['NVDA', 'IAU', 'QQQ'],
    weights={'NVDA': 0.6, 'IAU': 0.25, 'QQQ': 0.15}
)
res_df, prices, feats = monitor.run_analysis()
```

---

## 输出说明

### CSV 文件列

| 列名 | 说明 |
|------|------|
| `Health_Index_Portfolio` | 投资组合整体健康指数 (0~1) |
| `Health_Index_{ticker}` | 各资产个体健康指数 (0~1) |

### 健康指数解读

| 范围 | 状态 | 含义 |
|------|------|------|
| > 50% | 健康 | 系统多样性高，韧性强 |
| 30-50% | 警戒 | 相关性上升，分散效果减弱 |
| < 30% | 高风险 | 结构坍塌，系统性风险高 |

---

## 版本历史

| 版本 | 日期 | 变更 |
|------|------|------|
| 2.0.0 | 2026-02-03 | 新增权重支持、两层归一化、加权相关矩阵 |
