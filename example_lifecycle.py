"""
AWES 模块生命周期退化示例

本文件展示如何使用 ElectrolyzerFactory 进行多年时间序列计算，
并展示电解槽退化对能耗和产氢量的影响。

主要功能：
1. 创建多年时间序列（小时级数据）
2. 使用 compute_life_cycle_renewable 自动应用年度退化
3. 对比不同年份的能耗和产氢量变化
4. 展示年度统计趋势

使用方法：
  从项目根目录运行：python -m src.AWES.example_lifecycle
  或从 src 目录运行：python -m AWES.example_lifecycle
"""

import sys
from pathlib import Path

# 添加 src 目录到 Python 路径，以便导入模块
current_file = Path(__file__).resolve()
src_dir = current_file.parent.parent  # src 目录
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import numpy as np
import pandas as pd
from AWES.factory import ElectrolyzerFactory
from keys import Cols


def generate_multi_year_renewable_data(
    start_year=2025,
    num_years=5,
    hours_per_year=8760,
    seed=42,
    time_step_minutes=5
):
    """
    生成多年可再生功率时间序列
    
    参数:
        start_year: 起始年份
        num_years: 年数
        hours_per_year: 每年小时数（默认8760，即全年）
        seed: 随机种子，用于可重复性
        time_step_minutes: 时间步长（分钟），默认5分钟
    
    返回:
        pd.DataFrame: 包含 date_time 和 renewable 列的时间序列
    """
    np.random.seed(seed)
    
    # 生成时间索引（多年，每 time_step_minutes 分钟一个数据点）
    total_hours = num_years * hours_per_year
    total_periods = int(total_hours * 60 / time_step_minutes)  # 转换为时间步数
    time_index = pd.date_range(
        f'{start_year}-01-01 00:00:00',
        periods=total_periods,
        freq=f'{time_step_minutes}min'  # 使用分钟频率
    )
    
    # 模拟可再生功率（考虑季节性变化）
    # 基础功率范围：30000-45000 kW
    base_power = np.random.uniform(50000, 75000, size=total_periods)
    
    # 添加季节性变化（夏季功率较高）
    month = time_index.month
    seasonal_factor = 1.0 + 0.2 * np.sin(2 * np.pi * (month - 6) / 12)
    renewable_power = base_power * seasonal_factor
    
    # 添加日间变化（白天功率较高）
    hour = time_index.hour + time_index.minute / 60.0  # 考虑分钟部分
    daily_factor = 0.5 + 0.5 * np.sin(np.pi * (hour - 6) / 12)
    daily_factor = np.clip(daily_factor, 0.3, 1.0)
    renewable_power = renewable_power * daily_factor
    
    # 确保功率在合理范围内
    renewable_power = np.clip(renewable_power, 0, 50000)
    
    df_renewable = pd.DataFrame({
        Cols.date_time: time_index,
        Cols.renewable: renewable_power,
    })
    
    return df_renewable


def example_lifecycle_with_decay():
    """示例：多年时间序列与生命周期退化"""
    print("=" * 70)
    print("示例：多年时间序列与生命周期退化分析")
    print("=" * 70)
    print()
    
    # 创建工厂级电解器（设置退化率）
    factory = ElectrolyzerFactory(
        rated_total_power_kw=50000,          # 工厂额定总功率 (kW)
        rated_current_density=3000,          # 额定电流密度 (A/m²)
        rated_specific_energy_cost=52,       # 额定比能耗 (kWh/kg)
        load_min=0.2,                        # 最小负荷（20%）
        load_max=1.0,                        # 最大负荷（100%）
        rated_cell_voltage=1.8,              # 额定小室电压 (V)
        num_cell=400,                        # 电堆片数
        decay_rate=0.01,                     # 退化率（每年+1%能耗）
        refurbishment_years=[6],             # 第6年翻新（重置退化）
    )
    
    print("工厂配置:")
    summary = factory.get_installation_summary()
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"  退化率: {factory.decay_rate * 100:.1f}% /年")
    print(f"  翻新年份: {factory.refurbishment_years}")
    print()
    
    # 设置时间步长（5分钟）
    time_step_minutes = 5
    time_step_hours = time_step_minutes / 60.0
    
    # 生成多年时间序列（5年，每5分钟一个数据点）
    print("生成多年时间序列数据...")
    print(f"  时间步长: {time_step_minutes} 分钟 ({time_step_hours:.3f} 小时)")
    df_renewable = generate_multi_year_renewable_data(
        start_year=2025,
        num_years=5,
        hours_per_year=8760,
        seed=42,
        time_step_minutes=time_step_minutes
    )
    
    print(f"时间序列范围: {df_renewable[Cols.date_time].min()} 至 {df_renewable[Cols.date_time].max()}")
    print(f"总数据点数: {len(df_renewable):,} 个时间步 ({len(df_renewable) * time_step_hours:.1f} 小时)")
    print(f"可再生功率范围: [{df_renewable[Cols.renewable].min():.0f}, {df_renewable[Cols.renewable].max():.0f}] kW")
    print()
    
    # 使用生命周期计算方法（自动应用年度退化，启用渐进式循环轮换策略）
    print("执行生命周期计算（考虑年度退化，启用渐进式循环轮换策略）...")
    print(f"  注意：将对每个 {time_step_minutes} 分钟的数据都应用轮换策略进行计算")
    factory.enable_rotation = True  # 启用轮换策略
    factory.rotation_interval_h = 20.0  # 每20小时轮换一次
    factory.min_continuous_runtime_h = 8.0  # 最小连续运行时间8小时
    print(f"  轮换策略参数:")
    print(f"    - 轮换间隔: {factory.rotation_interval_h} 小时")
    print(f"    - 最小连续运行时间: {factory.min_continuous_runtime_h} 小时")
    
    # 重置状态计数器（用于验证）
    initial_total_runtime = sum(state['total_runtime_h'] for state in factory.unit_states.values())
    
    df_result = factory.compute_life_cycle_renewable(df_renewable, enable_rotation=True, time_step_hours=time_step_hours)
    
    # 验证：检查是否每个小时都计算了
    final_total_runtime = sum(state['total_runtime_h'] for state in factory.unit_states.values())
    total_runtime_increase = final_total_runtime - initial_total_runtime
    
    # 将可再生功率数据合并到结果中（用于统计）
    df_result[Cols.renewable] = df_renewable[Cols.renewable].values
    
    # 计算实际在线槽的总运行时间（所有时间步中在线槽数的总和）
    total_online_hours = df_result['num_online'].sum()
    
    print(f"计算结果数据点数: {len(df_result):,} 个时间步 ({len(df_result) * time_step_hours:.1f} 小时)")
    print(f"验证：")
    print(f"  - 所有槽的累计运行时间总和: {final_total_runtime:.1f} 小时")
    print(f"  - 累计运行时间增加: {total_runtime_increase:.1f} 小时")
    print(f"  - 所有时间步中在线槽数的总和: {total_online_hours * time_step_hours:.1f} 小时")
    print(f"  - 运行时间增加与总在线小时数匹配: {'✓' if abs(total_runtime_increase - total_online_hours * time_step_hours) < 10.0 else '✗'}")
    if abs(total_runtime_increase - total_online_hours * time_step_hours) >= 10.0:
        print(f"    差异: {abs(total_runtime_increase - total_online_hours * time_step_hours):.1f} 小时")
        print(f"    相对误差: {abs(total_runtime_increase - total_online_hours * time_step_hours) / (total_online_hours * time_step_hours) * 100:.2f}%")
    print()
    
    # 按年份分组统计
    df_result[Cols.year] = df_result[Cols.date_time].dt.year
    df_result['year_index'] = df_result[Cols.date_time].dt.year - df_result[Cols.date_time].dt.year.min() + 1
    
    # 年度统计
    print("=" * 70)
    print("年度统计对比（展示退化效果）")
    print("=" * 70)
    
    annual_stats = df_result.groupby(Cols.year).agg({
        Cols.renewable: 'sum',
        Cols.hydrogen_production: 'sum',
        'sec_kwh_per_kg': ['mean', 'min', 'max'],
        'num_online': 'mean',
        'curtailed_power_kw': 'sum',
        'used_power_kw': 'sum',
    }).round(2)
    
    # 格式化输出
    print("\n年度汇总:")
    print(f"{'年份':<8} {'总可再生功率':<15} {'总产氢量(kg)':<18} {'平均比能耗':<15} {'平均在线台数':<15}")
    print("-" * 70)
    
    for year in sorted(df_result[Cols.year].unique()):
        year_data = df_result[df_result[Cols.year] == year]
        total_renewable = year_data[Cols.renewable].sum() / 1000  # 转换为 MWh
        total_h2 = year_data[Cols.hydrogen_production].sum()
        avg_sec = year_data['sec_kwh_per_kg'].mean()
        avg_online = year_data['num_online'].mean()
        
        print(f"{year:<8} {total_renewable:>12.0f} MWh  {total_h2:>15.0f}  {avg_sec:>12.2f} kWh/kg  {avg_online:>12.1f}")
    
    print()
    
    # 展示退化趋势
    print("=" * 70)
    print("退化趋势分析")
    print("=" * 70)
    
    # 选择相同功率水平进行对比（例如30000 kW）
    comparison_power = 30000.0
    
    print(f"\n固定功率 {comparison_power:.0f} kW 在不同年份的表现:")
    print(f"{'年份':<8} {'比能耗(kWh/kg)':<18} {'产氢量(kg/h)':<18} {'能耗增长':<15}")
    print("-" * 70)
    
    for year_idx in range(1, 6):  # 第1年到第5年
        # 计算该年份对应的 elapsed years（考虑翻新）
        # 根据 factory 的逻辑，第6年翻新，所以：
        # 第1-5年：elapsed = year
        # 第6年及以后：elapsed = year - 6
        if year_idx < 6:
            elapsed = year_idx
        else:
            elapsed = year_idx - 6
        
        result = factory.compute_single_with_decay(
            comparison_power,
            years_elapsed=elapsed,
            return_metadata=True
        )
        
        sec = result['sec_kwh_per_kg']
        h2 = result[Cols.hydrogen_production]
        factor = result.get('sec_increase_factor', 1.0)
        
        # 计算相对第1年的增长
        if year_idx == 1:
            base_sec = sec
            growth = "基准"
        else:
            growth = f"+{(sec - base_sec) / base_sec * 100:.1f}%"
        
        print(f"第{year_idx}年    {sec:>15.2f}  {h2:>15.2f}  {growth:>15}")
    
    print()
    
    # 展示月度对比（选择第1年和第5年）
    print("=" * 70)
    print("月度对比：第1年 vs 第5年")
    print("=" * 70)
    
    year1_data = df_result[df_result[Cols.year] == df_result[Cols.year].min()].copy()
    year5_data = df_result[df_result[Cols.year] == df_result[Cols.year].max()].copy()
    
    if len(year1_data) > 0 and len(year5_data) > 0:
        year1_data['month'] = year1_data[Cols.date_time].dt.month
        year5_data['month'] = year5_data[Cols.date_time].dt.month
        
        monthly_year1 = year1_data.groupby('month').agg({
            Cols.hydrogen_production: 'sum',
            'sec_kwh_per_kg': 'mean',
        })
        
        monthly_year5 = year5_data.groupby('month').agg({
            Cols.hydrogen_production: 'sum',
            'sec_kwh_per_kg': 'mean',
        })
        
        print(f"\n{'月份':<6} {'第1年产氢(kg)':<18} {'第5年产氢(kg)':<18} {'变化':<12} {'第1年能耗':<15} {'第5年能耗':<15}")
        print("-" * 90)
        
        for month in range(1, 13):
            h2_1 = monthly_year1.loc[month, Cols.hydrogen_production] if month in monthly_year1.index else 0
            h2_5 = monthly_year5.loc[month, Cols.hydrogen_production] if month in monthly_year5.index else 0
            sec_1 = monthly_year1.loc[month, 'sec_kwh_per_kg'] if month in monthly_year1.index else np.nan
            sec_5 = monthly_year5.loc[month, 'sec_kwh_per_kg'] if month in monthly_year5.index else np.nan
            
            if h2_1 > 0:
                h2_change = (h2_5 - h2_1) / h2_1 * 100
                h2_change_str = f"{h2_change:+.1f}%"
            else:
                h2_change_str = "N/A"
            
            month_name = pd.Timestamp(2025, month, 1).strftime('%b')
            print(f"{month_name:<6} {h2_1:>15.0f}  {h2_5:>15.0f}  {h2_change_str:>12}  {sec_1:>12.2f} kWh/kg  {sec_5:>12.2f} kWh/kg")
    
    print()
    
    # 总结
    print("=" * 70)
    print("总结")
    print("=" * 70)
    
    first_year = df_result[Cols.year].min()
    last_year = df_result[Cols.year].max()
    
    first_year_data = df_result[df_result[Cols.year] == first_year]
    last_year_data = df_result[df_result[Cols.year] == last_year]
    
    first_avg_sec = first_year_data['sec_kwh_per_kg'].mean()
    last_avg_sec = last_year_data['sec_kwh_per_kg'].mean()
    first_total_h2 = first_year_data[Cols.hydrogen_production].sum()
    last_total_h2 = last_year_data[Cols.hydrogen_production].sum()
    
    sec_increase = (last_avg_sec - first_avg_sec) / first_avg_sec * 100
    h2_decrease = (last_total_h2 - first_total_h2) / first_total_h2 * 100
    
    print(f"\n从 {first_year} 年到 {last_year} 年（共 {last_year - first_year + 1} 年）:")
    print(f"  • 平均比能耗: {first_avg_sec:.2f} → {last_avg_sec:.2f} kWh/kg (增长 {sec_increase:.1f}%)")
    print(f"  • 年度总产氢量: {first_total_h2:,.0f} → {last_total_h2:,.0f} kg (变化 {h2_decrease:+.1f}%)")
    print(f"  • 退化率设置: {factory.decay_rate * 100:.1f}% /年")
    print(f"  • 理论退化: {(last_year - first_year) * factory.decay_rate * 100:.1f}%")
    print()
    
    # 展示各电解槽的开关次数统计
    print("=" * 70)
    print("各电解槽开关次数统计（轮换策略效果）")
    print("=" * 70)
    
    unit_states_df = factory.get_unit_states_summary()
    
    print(f"\n{'槽编号':<8} {'组号':<6} {'累计运行时间(小时)':<20} {'累计待机时间(小时)':<20} {'开关次数':<12} {'当前连续运行':<15} {'单次已关机时长(分钟)':<25}")
    print("-" * 120)
    
    for _, row in unit_states_df.iterrows():
        unit_id = int(row['unit_id'])
        group_id = int(row.get('group_id', unit_id // 3))
        total_runtime = row['total_runtime_h']
        total_idle = row.get('total_idle_h', 0.0)
        switch_count = int(row['switch_count'])
        continuous_runtime = row.get('continuous_runtime_h', 0.0)
        shutdown_duration_min = row.get('current_shutdown_duration_min', 0.0)
        
        print(f"槽 #{unit_id:<6} {group_id:<6} {total_runtime:>18.1f} 小时  {total_idle:>18.1f} 小时  {switch_count:>10} 次  {continuous_runtime:>13.1f} 小时  {shutdown_duration_min:>23.1f} 分钟")
    
    print()
    
    # 统计汇总
    total_switches = unit_states_df['switch_count'].sum()
    avg_switches = unit_states_df['switch_count'].mean()
    max_switches = unit_states_df['switch_count'].max()
    min_switches = unit_states_df['switch_count'].min()
    switch_std = unit_states_df['switch_count'].std()
    
    total_runtime_all = unit_states_df['total_runtime_h'].sum()
    avg_runtime_all = unit_states_df['total_runtime_h'].mean()
    max_runtime = unit_states_df['total_runtime_h'].max()
    min_runtime = unit_states_df['total_runtime_h'].min()
    runtime_std = unit_states_df['total_runtime_h'].std()
    
    print("汇总统计:")
    print(f"  总开关次数: {total_switches:,} 次")
    print(f"  平均开关次数: {avg_switches:.1f} 次/槽")
    print(f"  开关次数范围: [{min_switches}, {max_switches}] 次")
    print(f"  开关次数标准差: {switch_std:.1f} 次")
    print(f"  开关次数变异系数: {(switch_std / avg_switches * 100) if avg_switches > 0 else 0:.1f}%")
    print()
    print(f"  总累计运行时间: {total_runtime_all:,.1f} 小时")
    print(f"  平均累计运行时间: {avg_runtime_all:.1f} 小时/槽")
    print(f"  运行时间范围: [{min_runtime:.1f}, {max_runtime:.1f}] 小时")
    print(f"  运行时间标准差: {runtime_std:.1f} 小时")
    print(f"  运行时间变异系数: {(runtime_std / avg_runtime_all * 100) if avg_runtime_all > 0 else 0:.1f}%")
    print()
    
    # 评估轮换策略效果
    if switch_std > 0:
        print("轮换策略效果评估:")
        if switch_std / avg_switches < 0.1:
            print("  ✓ 开关次数分布均匀，轮换策略效果良好")
        elif switch_std / avg_switches < 0.2:
            print("  ⚠ 开关次数分布较为均匀，轮换策略基本有效")
        else:
            print("  ✗ 开关次数分布不均匀，可能需要调整轮换策略")
        
        if runtime_std / avg_runtime_all < 0.1:
            print("  ✓ 运行时间分布均匀，实现了平均退化目标")
        elif runtime_std / avg_runtime_all < 0.2:
            print("  ⚠ 运行时间分布较为均匀，基本实现平均退化")
        else:
            print("  ✗ 运行时间分布不均匀，未完全实现平均退化")
    
    print()
    
    # 展示各电解槽组的单次关机时长统计
    print("=" * 70)
    print("各电解槽组单次已关机时长统计")
    print("=" * 70)
    
    group_states_df = factory.get_group_states_summary()
    
    print(f"\n{'组号':<6} {'组内槽编号':<20} {'单次已关机时长(分钟)':<25}")
    print("-" * 55)
    
    for _, row in group_states_df.iterrows():
        group_id = int(row['group_id'])
        units_in_group = row['units_in_group']
        shutdown_duration_min = row.get('current_shutdown_duration_min', 0.0)
        units_str = ', '.join([f"#{uid}" for uid in units_in_group])
        
        print(f"组 {group_id:<4} {units_str:<20} {shutdown_duration_min:>23.1f} 分钟")
    
    print()
    print("=" * 70)
    print("计算完成！")
    print("=" * 70)


if __name__ == "__main__":
    """主函数：运行生命周期退化示例"""
    print("\n" + "=" * 70)
    print("AWES 模块生命周期退化示例")
    print("=" * 70 + "\n")
    
    try:
        example_lifecycle_with_decay()
        
    except Exception as e:
        print(f"运行出错: {e}")
        import traceback
        traceback.print_exc()

