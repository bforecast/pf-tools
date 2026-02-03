"""
加权投资组合健康监控器 (Weighted Portfolio Health Monitor)

基于归一化结构熵计算投资组合健康指数，支持：
- 自定义资产权重配置
- 两层归一化（消除量纲和基期差异）
- 加权相关矩阵
- 有效维度调整

版本: 2.0.0
日期: 2026-02-03
"""

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import entropy
import matplotlib.pyplot as plt
import matplotlib
from typing import Dict, List, Optional

# 设置支持中文的字体
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei', 'Microsoft YaHei', 'SimSun', 'Arial Unicode MS', 'Lucida Grande', 'WenQuanYi Micro Hei']
matplotlib.rcParams['axes.unicode_minus'] = False


class WeightedPortfolioHealthMonitor:
    """加权投资组合健康监控器"""
    
    def __init__(self, tickers: List[str], weights: Optional[Dict[str, float]] = None, window: int = 30):
        """
        初始化监控器
        
        Args:
            tickers: 资产代码列表，如 ['NVDA', 'IAU', 'QQQ']
            weights: 权重字典，如 {'NVDA': 0.6, 'IAU': 0.25, 'QQQ': 0.15}
                     如果为 None，则使用等权配置
            window: 滚动窗口天数，默认 30
        """
        self.tickers = tickers
        self.window = window
        self.features = ['RSI', 'BBW', 'ATR', 'VolOsc', 'CMF']
        
        # 处理权重
        if weights is None:
            self.weights = {t: 1.0 / len(tickers) for t in tickers}
        else:
            # 归一化权重确保和为1
            total = sum(weights.get(t, 0) for t in tickers)
            if total == 0:
                raise ValueError("权重总和不能为0")
            self.weights = {t: weights.get(t, 0) / total for t in tickers}
        
        # 计算 Herfindahl-Hirschman 指数 (HHI) 和有效资产数
        self.hhi = sum(w ** 2 for w in self.weights.values())
        self.n_eff = 1.0 / self.hhi
        
        print(f"[初始化] 资产: {tickers}")
        print(f"[初始化] 权重: {self.weights}")
        print(f"[初始化] HHI: {self.hhi:.4f}, 有效资产数: {self.n_eff:.2f}")

    def _normalize_columns(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        对 DataFrame 每列进行 Z-score 标准化
        
        Args:
            data: 输入 DataFrame
            
        Returns:
            标准化后的 DataFrame，均值≈0，标准差≈1
        """
        return (data - data.mean()) / (data.std() + 1e-9)

    def _apply_feature_weights(self, standardized_data: pd.DataFrame) -> pd.DataFrame:
        """
        对已标准化数据应用 sqrt(权重) 缩放
        
        Args:
            standardized_data: 已标准化的 DataFrame，列顺序为 [Asset1_feat1, ..., AssetN_feat5]
            
        Returns:
            加权后的 DataFrame
        """
        result = standardized_data.copy()
        
        # 构造每列对应的 sqrt(权重)
        sqrt_weights = []
        for ticker in self.tickers:
            w = self.weights[ticker]
            sqrt_weights.extend([np.sqrt(w)] * 5)  # 每资产5个特征
        
        # 应用权重
        for i, col in enumerate(result.columns):
            if i < len(sqrt_weights):
                result.iloc[:, i] = result.iloc[:, i] * sqrt_weights[i]
        
        return result

    def get_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        为单只资产提取 5 维行为指纹，并进行第一层归一化
        
        Args:
            df: 包含 OHLCV 数据的 DataFrame
            
        Returns:
            归一化后的 5 个指标 DataFrame
        """
        f = pd.DataFrame(index=df.index)
        
        # 根据数据结构获取相应列
        if 'Adj Close' in df.columns:
            c, h, l, v = df['Adj Close'], df['High'], df['Low'], df['Volume']
        else:
            c, h, l, v = df['Close'], df['High'], df['Low'], df['Volume']
        
        # 1. RSI (动量)
        delta = c.diff()
        g = (delta.where(delta > 0, 0)).rolling(14).mean()
        ls = (-delta.where(delta < 0, 0)).rolling(14).mean()
        f['RSI'] = 100 - (100 / (1 + g / (ls + 1e-9)))
        
        # 2. BBW (波动率)
        f['BBW'] = (4 * c.rolling(20).std()) / (c.rolling(20).mean() + 1e-9)
        
        # 3. ATR (风险范围)
        tr = pd.concat([h - l, abs(h - c.shift()), abs(l - c.shift())], axis=1).max(axis=1)
        f['ATR'] = tr.rolling(14).mean() / (c + 1e-9)
        
        # 4. VolOsc (活跃度)
        f['VolOsc'] = (v.rolling(5).mean() - v.rolling(20).mean()) / (v.rolling(20).mean() + 1e-9)
        
        # 5. CMF (资金流)
        mfv = ((c - l) - (h - c)) / (h - l + 1e-9) * v
        f['CMF'] = mfv.rolling(20).sum() / (v.rolling(20).sum() + 1e-9)
        
        # 第一层归一化：全时序 Z-score
        f = f.dropna()
        f = self._normalize_columns(f)
        
        return f

    def calculate_health_score(self, combined_data: pd.DataFrame, for_portfolio: bool = False) -> Optional[float]:
        """
        计算归一化健康熵 (Standardized Health Index)
        
        Args:
            combined_data: 特征矩阵 (rows=时间, cols=特征)
            for_portfolio: True=计算组合健康(应用权重), False=计算单资产健康
            
        Returns:
            健康指数 (0~1)，或 None（如果计算失败）
        """
        # 第二层归一化：窗口内 Z-score
        standardized = self._normalize_columns(combined_data)
        
        # 如果是组合计算，应用加权
        if for_portfolio:
            standardized = self._apply_feature_weights(standardized)
        
        # 计算相关矩阵
        corr_matrix = standardized.corr()
        
        # 检查相关矩阵是否有效
        if corr_matrix.isna().any().any():
            return None
        
        # 特征值分解
        try:
            eigvals = np.linalg.eigvals(np.nan_to_num(corr_matrix)).real
            eigvals = np.abs(eigvals)
        except np.linalg.LinAlgError:
            return None
        
        # 计算冯·诺依曼熵 (base=2)
        p = eigvals / eigvals.sum()
        h_actual = entropy(p, base=2)
        
        # 有效维度
        if for_portfolio:
            D = 5 * self.n_eff  # 使用有效资产数
        else:
            D = combined_data.shape[1]  # 单资产 = 5
        
        h_max = np.log2(D) if D > 1 else 1
        
        # 归一化健康得分
        if h_max == 0:
            health_index = 0
        else:
            health_index = h_actual / h_max
        
        return np.clip(health_index, 0, 1)

    def run_analysis(self):
        """
        运行完整分析
        
        Returns:
            results_df: 健康指数 DataFrame
            all_prices: 价格数据字典
            all_feats: 特征数据列表
        """
        # 1. 抓取数据
        print("[分析] 下载数据...")
        raw = yf.download(self.tickers, period="2y")
        
        # 2. 构建特征
        all_feats = []
        all_prices = {}
        
        for t in self.tickers:
            if isinstance(raw.columns, pd.MultiIndex):
                t_df = raw.xs(t, axis=1, level=1)
                all_prices[t] = raw['Close'][t]
            else:
                t_df = raw
                all_prices[self.tickers[0]] = raw['Close']
            all_feats.append(self.get_indicators(t_df))
        
        # 找到公共索引
        common_idx = all_feats[0].index
        for f in all_feats[1:]:
            common_idx = common_idx.intersection(f.index)
        
        print(f"[分析] 公共数据点: {len(common_idx)}")
        
        # 3. 滚动计算健康指数
        results = []
        for i in range(self.window, len(common_idx)):
            curr_date = common_idx[i]
            
            # 计算组合健康 (Combined，应用权重)
            combined = pd.concat([f.loc[:curr_date].tail(self.window) for f in all_feats], axis=1)
            portfolio_health = self.calculate_health_score(combined, for_portfolio=True)
            
            row = {'Date': curr_date, 'Health_Index_Portfolio': portfolio_health}
            
            # 计算各资产个体健康 (不应用权重)
            for j, ticker in enumerate(self.tickers):
                asset_feats = all_feats[j].loc[:curr_date].tail(self.window)
                asset_health = self.calculate_health_score(asset_feats, for_portfolio=False)
                row[f'Health_Index_{ticker}'] = asset_health
            
            if portfolio_health is not None:
                results.append(row)
        
        # 转换为 DataFrame
        results_df = pd.DataFrame(results).set_index('Date')
        
        print(f"[分析] 计算完成，有效数据点: {len(results_df)}")
        
        return results_df, all_prices, all_feats

    def visualize(self, results: pd.DataFrame, all_prices: dict):
        """
        可视化健康指数和资产价格走势
        
        Args:
            results: 健康指数 DataFrame
            all_prices: 价格数据字典
        """
        n_assets = len(self.tickers)
        n_subplots = n_assets + 2

        plt.figure(figsize=(14, 4 * n_subplots))
        
        # 计算加权投资组合价格
        portfolio_prices = pd.DataFrame()
        for ticker in self.tickers:
            if ticker in all_prices:
                common_dates = results.index.intersection(all_prices[ticker].index)
                if len(common_dates) > 0:
                    aligned_price = all_prices[ticker].reindex(common_dates)
                    # 按权重加权
                    portfolio_prices[ticker] = aligned_price * self.weights[ticker]
        
        # 加权投资组合价值 (初始归一化后再加权)
        if not portfolio_prices.empty:
            weighted_portfolio = portfolio_prices.sum(axis=1)
        
        # --- 1. 绘制各资产价格 ---
        for i, ticker in enumerate(self.tickers):
            ax1 = plt.subplot(n_subplots, 1, i + 1)
            
            if ticker in all_prices:
                prices = all_prices[ticker]
                common_dates = results.index.intersection(prices.index)
                
                if len(common_dates) > 0:
                    aligned_prices = prices.reindex(common_dates)
                    col_name = f'Health_Index_{ticker}'
                    if col_name in results.columns:
                        health_values = results.reindex(common_dates)[col_name] * 100
                    else:
                        health_values = pd.Series(np.nan, index=common_dates)

                    valid_mask = ~health_values.isna()
                    if valid_mask.any():
                        ax1.scatter(common_dates[valid_mask], aligned_prices[valid_mask], 
                                    c=health_values[valid_mask], cmap='RdYlGn', s=10, alpha=0.8)
                    
                    weight_pct = self.weights[ticker] * 100
                    ax1.set_title(f"{ticker} Price (Weight: {weight_pct:.1f}%, Color = Health Index)")
                    ax1.set_ylabel("Price ($)")
                    ax1.grid(True, alpha=0.3)
                    
                    # 添加右侧百分比变化标尺
                    ax2 = ax1.twinx()
                    first_price = aligned_prices.iloc[0]
                    pct_change = (aligned_prices - first_price) / first_price * 100
                    ax2.set_ylim((ax1.get_ylim()[0] - first_price) / first_price * 100,
                                 (ax1.get_ylim()[1] - first_price) / first_price * 100)
                    ax2.set_ylabel("Change (%)", color='gray')
                    ax2.tick_params(axis='y', labelcolor='gray')
        
        # --- 2. 绘制加权投资组合价格 ---
        ax1 = plt.subplot(n_subplots, 1, n_assets + 1)
        if not portfolio_prices.empty and not weighted_portfolio.isna().all():
            common_dates = results.index.intersection(weighted_portfolio.index)
            if len(common_dates) > 0:
                aligned_portfolio = weighted_portfolio.reindex(common_dates)
                health_values = results.reindex(common_dates)['Health_Index_Portfolio'] * 100
                
                valid_mask = ~health_values.isna()
                if valid_mask.any():
                    ax1.scatter(common_dates[valid_mask], aligned_portfolio[valid_mask], 
                                c=health_values[valid_mask], cmap='RdYlGn', s=12, alpha=0.9)
                
                ax1.set_title(f"Weighted Portfolio (N_eff={self.n_eff:.2f}, Color = Portfolio Health)")
                ax1.set_ylabel("Portfolio Value ($)")
                ax1.grid(True, alpha=0.3)
                
                # 添加右侧百分比变化标尺
                ax2 = ax1.twinx()
                first_value = aligned_portfolio.iloc[0]
                ax2.set_ylim((ax1.get_ylim()[0] - first_value) / first_value * 100,
                             (ax1.get_ylim()[1] - first_value) / first_value * 100)
                ax2.set_ylabel("Change (%)", color='gray')
                ax2.tick_params(axis='y', labelcolor='gray')
        
        # --- 3. 绘制健康指数对比 ---
        plt.subplot(n_subplots, 1, n_assets + 2)
        
        colors = ['tab:blue', 'tab:orange', 'tab:purple', 'tab:brown', 'tab:pink', 'tab:cyan']
        for i, ticker in enumerate(self.tickers):
            col_name = f'Health_Index_{ticker}'
            if col_name in results.columns:
                h_data = results[col_name].dropna() * 100
                if not h_data.empty:
                    color = colors[i % len(colors)]
                    plt.plot(h_data.index, h_data, label=f'{ticker} ({self.weights[ticker]*100:.0f}%)', 
                             color=color, linewidth=1, alpha=0.6, linestyle='--')

        valid_health = results['Health_Index_Portfolio'].dropna() * 100
        if not valid_health.empty:
            plt.plot(valid_health.index, valid_health, color='darkgreen', linewidth=2.5, 
                     label=f'Portfolio (N_eff={self.n_eff:.2f})')
        
        plt.axhline(y=50, color='orange', linestyle=':', alpha=0.5)
        plt.axhline(y=30, color='red', linestyle=':', alpha=0.5)
        
        plt.fill_between(results.index, 0, 30, color='red', alpha=0.05, label='High Risk (<30)')
        plt.fill_between(results.index, 30, 50, color='orange', alpha=0.05, label='Attention (30-50)')
        plt.fill_between(results.index, 50, 100, color='green', alpha=0.05, label='Healthy (>50)')
        
        plt.title("Health Index Comparison: Individual Assets vs Weighted Portfolio")
        plt.ylabel("Health Index (%)")
        plt.xlabel("Date")
        plt.legend(loc='lower left', ncol=2, fontsize='small')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('weighted_portfolio_health_monitor.png', dpi=300, bbox_inches='tight')
        plt.show()


# --- 主程序 ---
if __name__ == "__main__":
    # 示例：自定义权重配置
    assets = ['NVDA', 'IAU', 'QQQ']
    custom_weights = {'NVDA': 0.6, 'IAU': 0.25, 'QQQ': 0.15}
    
    monitor = WeightedPortfolioHealthMonitor(
        tickers=assets,
        weights=custom_weights
    )
    
    res_df, prices, feats = monitor.run_analysis()
    
    # 报告
    total_points = len(res_df)
    valid_points = len(res_df.dropna())
    
    print(f"\n=== 加权投资组合健康报告 ===")
    print(f"监控资产: {assets}")
    print(f"权重配置: {custom_weights}")
    print(f"有效资产数 (N_eff): {monitor.n_eff:.2f}")
    print(f"数据点数: {valid_points}/{total_points}")
    
    if valid_points > 0:
        latest_health = res_df['Health_Index_Portfolio'].dropna().iloc[-1] * 100
        print(f"当前投资组合健康指数: {latest_health:.1f}%")
        
        if latest_health < 30:
            print("[警告] 低熵坍塌，系统性风险极高！")
        elif latest_health < 50:
            print("[注意] 结构收敛，分散效果减弱。")
        else:
            print("[正常] 高熵健康，系统韧性良好。")
    
    # 保存 CSV
    output_file = 'weighted_portfolio_health_results.csv'
    res_df.to_csv(output_file)
    print(f"结果已保存: {output_file}")
    
    # 可视化
    monitor.visualize(res_df, prices)
