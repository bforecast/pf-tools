"""
加权投资组合健康监控器 - 测试文件

测试用例：
- T1: 等权配置默认值
- T2: 自定义权重计算
- T3: 归一化函数
- T4: 权重应用函数
- T5: 健康指数范围
- T6: 集中配置 vs 等权配置对比
"""

import numpy as np
import pandas as pd
import sys
from pathlib import Path

# 添加路径
sys.path.insert(0, str(Path(__file__).parent))

from weighted_portfolio_health_monitor import WeightedPortfolioHealthMonitor


def test_equal_weights():
    """T1: 不传权重时，默认等权，n_eff = N"""
    print("\n=== T1: 等权配置测试 ===")
    
    tickers = ['NVDA', 'IAU', 'QQQ']
    monitor = WeightedPortfolioHealthMonitor(tickers=tickers, weights=None)
    
    # 验证等权
    expected_weight = 1.0 / len(tickers)
    for ticker in tickers:
        assert abs(monitor.weights[ticker] - expected_weight) < 1e-9, \
            f"权重不正确: {ticker} = {monitor.weights[ticker]}, 期望 {expected_weight}"
    
    # 验证 n_eff = N
    assert abs(monitor.n_eff - len(tickers)) < 1e-9, \
        f"有效资产数不正确: {monitor.n_eff}, 期望 {len(tickers)}"
    
    print(f"✓ 权重: {monitor.weights}")
    print(f"✓ N_eff = {monitor.n_eff:.2f} (等于资产数 {len(tickers)})")
    print("T1 通过!")


def test_custom_weights():
    """T2: 传入自定义权重，验证 n_eff 计算正确"""
    print("\n=== T2: 自定义权重测试 ===")
    
    tickers = ['NVDA', 'IAU', 'QQQ']
    weights = {'NVDA': 0.6, 'IAU': 0.25, 'QQQ': 0.15}
    
    monitor = WeightedPortfolioHealthMonitor(tickers=tickers, weights=weights)
    
    # 验证权重归一化
    total_weight = sum(monitor.weights.values())
    assert abs(total_weight - 1.0) < 1e-9, f"权重总和不为1: {total_weight}"
    
    # 验证 HHI 和 n_eff
    expected_hhi = 0.6**2 + 0.25**2 + 0.15**2  # 0.36 + 0.0625 + 0.0225 = 0.445
    expected_n_eff = 1.0 / expected_hhi  # ≈ 2.247
    
    assert abs(monitor.hhi - expected_hhi) < 1e-9, \
        f"HHI 不正确: {monitor.hhi}, 期望 {expected_hhi}"
    assert abs(monitor.n_eff - expected_n_eff) < 1e-9, \
        f"N_eff 不正确: {monitor.n_eff}, 期望 {expected_n_eff}"
    
    print(f"✓ 权重: {monitor.weights}")
    print(f"✓ HHI = {monitor.hhi:.4f} (期望 {expected_hhi:.4f})")
    print(f"✓ N_eff = {monitor.n_eff:.2f} (期望 {expected_n_eff:.2f})")
    print("T2 通过!")


def test_normalize_columns():
    """T3: 验证归一化后均值≈0，标准差≈1"""
    print("\n=== T3: 归一化函数测试 ===")
    
    # 创建测试数据
    np.random.seed(42)
    data = pd.DataFrame({
        'A': np.random.randn(100) * 10 + 50,  # 均值50，标准差10
        'B': np.random.randn(100) * 100 + 1000,  # 均值1000，标准差100
        'C': np.random.randn(100) * 0.1 + 0.5,  # 均值0.5，标准差0.1
    })
    
    monitor = WeightedPortfolioHealthMonitor(tickers=['TEST'], weights=None)
    normalized = monitor._normalize_columns(data)
    
    for col in normalized.columns:
        mean = normalized[col].mean()
        std = normalized[col].std()
        assert abs(mean) < 1e-6, f"列 {col} 均值不为0: {mean}"
        assert abs(std - 1.0) < 0.1, f"列 {col} 标准差不为1: {std}"
        print(f"✓ 列 {col}: 均值={mean:.6f}, 标准差={std:.4f}")
    
    print("T3 通过!")


def test_apply_feature_weights():
    """T4: 验证权重应用后数据缩放正确"""
    print("\n=== T4: 权重应用函数测试 ===")
    
    tickers = ['A', 'B']
    weights = {'A': 0.8, 'B': 0.2}
    
    monitor = WeightedPortfolioHealthMonitor(tickers=tickers, weights=weights)
    
    # 创建已标准化数据 (2资产 * 5特征 = 10列)
    data = pd.DataFrame(np.ones((10, 10)), columns=[f'col_{i}' for i in range(10)])
    
    weighted = monitor._apply_feature_weights(data)
    
    # 前5列应该乘以 sqrt(0.8) ≈ 0.894
    # 后5列应该乘以 sqrt(0.2) ≈ 0.447
    sqrt_08 = np.sqrt(0.8)
    sqrt_02 = np.sqrt(0.2)
    
    for i in range(5):
        assert abs(weighted.iloc[0, i] - sqrt_08) < 1e-6, \
            f"列 {i} 权重应用错误: {weighted.iloc[0, i]}, 期望 {sqrt_08}"
    for i in range(5, 10):
        assert abs(weighted.iloc[0, i] - sqrt_02) < 1e-6, \
            f"列 {i} 权重应用错误: {weighted.iloc[0, i]}, 期望 {sqrt_02}"
    
    print(f"✓ 资产A (w=0.8) 特征缩放为 sqrt(0.8) = {sqrt_08:.4f}")
    print(f"✓ 资产B (w=0.2) 特征缩放为 sqrt(0.2) = {sqrt_02:.4f}")
    print("T4 通过!")


def test_health_score_range():
    """T5: 验证健康指数在 [0, 1] 范围内"""
    print("\n=== T5: 健康指数范围测试 ===")
    
    monitor = WeightedPortfolioHealthMonitor(tickers=['TEST'], weights=None)
    
    # 创建各种测试数据
    test_cases = [
        # 完全随机（应该高熵）
        pd.DataFrame(np.random.randn(30, 5)),
        # 完全相关（应该低熵）
        pd.DataFrame(np.tile(np.arange(30).reshape(-1, 1), 5) + np.random.randn(30, 5) * 0.01),
    ]
    
    for i, data in enumerate(test_cases):
        data.columns = ['RSI', 'BBW', 'ATR', 'VolOsc', 'CMF']
        health = monitor.calculate_health_score(data, for_portfolio=False)
        
        if health is not None:
            assert 0 <= health <= 1, f"健康指数超出范围: {health}"
            print(f"✓ 测试用例 {i+1}: 健康指数 = {health:.4f} (在 [0,1] 范围内)")
        else:
            print(f"✓ 测试用例 {i+1}: 返回 None (矩阵无效)")
    
    print("T5 通过!")


def test_concentrated_vs_equal():
    """T6: 集中配置的健康天花板应低于等权配置"""
    print("\n=== T6: 集中配置 vs 等权配置对比 ===")
    
    tickers = ['NVDA', 'IAU', 'QQQ']
    
    # 等权配置
    monitor_equal = WeightedPortfolioHealthMonitor(tickers=tickers, weights=None)
    
    # 集中配置
    weights_concentrated = {'NVDA': 0.9, 'IAU': 0.05, 'QQQ': 0.05}
    monitor_concentrated = WeightedPortfolioHealthMonitor(tickers=tickers, weights=weights_concentrated)
    
    # 验证有效维度
    d_eff_equal = 5 * monitor_equal.n_eff
    d_eff_concentrated = 5 * monitor_concentrated.n_eff
    
    assert d_eff_concentrated < d_eff_equal, \
        f"集中配置的有效维度应较小: {d_eff_concentrated} >= {d_eff_equal}"
    
    # 验证理论最大熵
    h_max_equal = np.log2(d_eff_equal)
    h_max_concentrated = np.log2(d_eff_concentrated)
    
    assert h_max_concentrated < h_max_equal, \
        f"集中配置的最大熵应较小: {h_max_concentrated} >= {h_max_equal}"
    
    print(f"✓ 等权配置: N_eff={monitor_equal.n_eff:.2f}, D_eff={d_eff_equal:.2f}, H_max={h_max_equal:.4f}")
    print(f"✓ 集中配置: N_eff={monitor_concentrated.n_eff:.2f}, D_eff={d_eff_concentrated:.2f}, H_max={h_max_concentrated:.4f}")
    print(f"✓ 集中配置的健康天花板 ({h_max_concentrated:.4f}) < 等权 ({h_max_equal:.4f})")
    print("T6 通过!")


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("开始运行测试...")
    print("=" * 60)
    
    tests = [
        test_equal_weights,
        test_custom_weights,
        test_normalize_columns,
        test_apply_feature_weights,
        test_health_score_range,
        test_concentrated_vs_equal,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"✗ 测试失败: {e}")
            failed += 1
        except Exception as e:
            print(f"✗ 测试异常: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"测试完成: {passed} 通过, {failed} 失败")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
