import math
from typing import Iterable, Tuple, Union, Optional, Dict, Sequence

import numpy as np
import pandas as pd

from .electrolzyer import ELectrolyzer
from keys import Cols



class ElectrolyzerFactory:
    """
    电解工厂级快速计算器（基于单槽 ELectrolyzer）。

    设计目标：
    - 仅实例化一个 `ELectrolyzer`（变量名固定为 `electrolyzer`），工厂台数用计数器表示。
    - 支持单点与批量输入功率（kW）下的：开机台数、单槽平均功率、平均能耗（kWh/kg）、小时产氢量（kg/h）、弃功率（kW）。
    - 功率分配遵从“低功率优先运行在最低能耗点”的策略：
        当总功率低于单槽最优功率时，暂不开机（置为弃功率）；
        当总功率较低但高于最优功率时，开启尽可能少的电解槽，使每台功率尽量 ≥ 最优功率且尽量接近它；
        当总功率足够高时，全部开机，且若超过单槽最大功率上限则产生弃功率。

    关键约束与约定：
    - 产氢量按“功率 / 比能耗(kWh/kg)”计算。
    - 单槽功率-能耗关系来自 `ELectrolyzer.get_power_energy_cost_curve()` 与 `query_by_power_array()`；
      因此初始化 `ELectrolyzer` 时需具备构建功率曲线的必要参数（例如额定电压与电堆片数）。
    - 工厂台数通过 `ELectrolyzer.get_rated_power()` 推导：`ceil(rated_total_power_kw / rated_power_per_unit_kw)`。
      若无法获得额定功率，将抛出以“缺少 get_rated_power”为核心的异常消息（不暴露内部依赖细节）。
    """

    def __init__(
        self,
        *,
        rated_total_power_kw: float,
        rated_current_density: float,
        rated_specific_energy_cost: float,
        load_min: Union[float, int],
        load_max: Union[float, int],
        # 下述参数将透传给 ELectrolyzer，以构建功率相关曲线
        rated_cell_voltage: Optional[float] = None,
        num_cell: Optional[int] = None,
        electrode_diameter_cm: float = 1.85,
        power_lut_step: float = 1.0,
        allow_extrapolation: bool = False,
        load_mode: str = "auto",
        # 退化参数：每年比能耗按比例增加（例如 0.01 -> 每年 +1%）
        decay_rate: float = 0.01,
        refurbishment_years: Union[int, Iterable[int]] = 6,
        dtype=float,
        # ------------------------------
        # 储氢相关策略参数（新增，可选）
        # ------------------------------
        storage_capacity_kg: float = 0.0,
        storage_soc_min: float = 0.0,
        storage_soc_max: float = 1.0,
        storage_soc_init: float = 0.5,
        overflow_policy: str = "scale",
    ) -> None:
        # ---------- 基础输入校验 ----------
        if rated_total_power_kw is None or float(rated_total_power_kw) < 0:
            raise ValueError("rated_total_power_kw must be non-negative")
        self.rated_total_power_kw: float = float(rated_total_power_kw)
        # 退化率（允许为零或负数以支持敏感性分析）
        self.decay_rate: float = float(decay_rate)
        
        # 解析翻新年份列表，确保升序且无重复
        if isinstance(refurbishment_years, int):
            self.refurbishment_years = [refurbishment_years]
        elif isinstance(refurbishment_years, (list, tuple, set)):
            self.refurbishment_years = sorted(list(set(refurbishment_years)))
        else:
             # Fallback: try to iterate, or default to empty list if None/invalid
            try:
                self.refurbishment_years = sorted(list(set([int(y) for y in refurbishment_years])))
            except (TypeError, ValueError):
                self.refurbishment_years = []

        # ---------- 实例化单个 ELectrolyzer ----------
        self.electrolyzer: ELectrolyzer = ELectrolyzer(
            rated_current_density=rated_current_density,
            rated_specific_energy_cost=rated_specific_energy_cost,
            load_min=load_min,
            load_max=load_max,
            allow_extrapolation=allow_extrapolation,
            dtype=dtype,
            load_mode=load_mode,
            rated_cell_voltage=rated_cell_voltage,
            num_cell=num_cell,
            electrode_diameter_cm=electrode_diameter_cm,
            power_lut_step=power_lut_step,
        )

        # ---------- 单槽额定功率与台数 ----------
        try:
            rated_power_per_unit_kw = float(self.electrolyzer.get_rated_power())
        except Exception as exc:  # noqa: BLE001 - 统一对外错误口径
            raise ValueError(
                "ELectrolyzer.get_rated_power unavailable; please ensure the electrolyzer is properly configured."
            ) from exc

        if rated_power_per_unit_kw <= 0:
            raise ValueError("get_rated_power returned non-positive value")

        if self.rated_total_power_kw == 0:
            self.num_units: int = 0
        else:
            # 固定设置为12个电解槽
            self.num_units: int = 12

        # ---------- 单槽功率范围与最优点 ----------
        try:
            p_min_kw, p_max_kw = self.electrolyzer.get_operating_power_range()
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "operating power range unavailable from ELectrolyzer"
            ) from exc
        self.per_unit_power_min_kw: float = float(p_min_kw)
        self.per_unit_power_max_kw: float = float(p_max_kw)

        # 从功率-能耗曲线中找到单槽最低能耗对应的功率（最优工作点）
        p_curve, sec_curve = self.electrolyzer.get_power_energy_cost_curve(step=None)
        idx_min = int(np.argmin(sec_curve))
        self.optimal_power_kw: float = float(p_curve[idx_min])
        self.optimal_sec_kwh_per_kg: float = float(sec_curve[idx_min])

        # ---------- 储氢策略（基础校验与存储） ----------
        self.storage_capacity_kg: float = max(0.0, float(storage_capacity_kg))
        self.storage_soc_min: float = float(storage_soc_min)
        self.storage_soc_max: float = float(storage_soc_max)
        self.storage_soc_init: float = float(storage_soc_init)
        self.overflow_policy: str = str(overflow_policy).lower()

        # 约束边界：确保比例在 [0,1] 且 min <= max；初始比例落在区间内
        if not (0.0 <= self.storage_soc_min <= 1.0):
            raise ValueError("storage_soc_min must be within [0, 1]")
        if not (0.0 <= self.storage_soc_max <= 1.0):
            raise ValueError("storage_soc_max must be within [0, 1]")
        if self.storage_soc_min > self.storage_soc_max:
            raise ValueError("storage_soc_min must be <= storage_soc_max")
        if not (0.0 <= self.storage_soc_init <= 1.0):
            raise ValueError("storage_soc_init must be within [0, 1]")
        if self.overflow_policy not in ("scale", "curtail_all"):
            raise ValueError("overflow_policy must be 'scale' or 'curtail_all'")
        
        # ---------- 电解槽分组配置（4组，每组3个） ----------
        # 组0: 槽0-2, 组1: 槽3-5, 组2: 槽6-8, 组3: 槽9-11
        self.num_groups: int = 4
        self.units_per_group: int = 3
        if self.num_units > 0:
            assert self.num_units == 12, f"电解槽数量必须为12个，当前为{self.num_units}"
            assert self.num_groups * self.units_per_group == self.num_units, "分组配置错误"
        
        # ---------- 电解槽状态跟踪（用于轮换策略） ----------
        # 每个槽的状态：包含运行时间、待机时间、开关次数等
        self.unit_states: Dict[int, Dict[str, Union[float, int, Optional[float]]]] = {
            i: {
                'total_runtime_h': 0.0,      # 累计运行时间（小时）
                'total_idle_h': 0.0,        # 累计待机时间（小时）
                'switch_count': 0,          # 开关次数
                'last_switch_time': None,   # 上次开关时间（用于统计）
                'continuous_runtime_h': 0.0, # 当前连续运行时间（小时）
                'continuous_idle_h': 0.0,    # 当前连续待机时间（小时）
                'current_shutdown_duration_min': 0.0,  # 当前单次已关机时长（分钟）
                'last_shutdown_start_time_h': None,  # 上次关机开始时间（小时）
            }
            for i in range(self.num_units)
        }
        # 每组的状态跟踪
        self.group_states: Dict[int, Dict[str, Union[float, Optional[float]]]] = {
            g: {
                'current_shutdown_duration_min': 0.0,  # 当前单次已关机时长（分钟）
                'last_shutdown_start_time_h': None,  # 上次关机开始时间（小时）
            }
            for g in range(self.num_groups)
        }
        self.enable_rotation: bool = True  # 是否启用轮换策略
        # 渐进式循环轮换策略参数
        self.rotation_interval_h: float = 20.0  # 轮换间隔（小时），例如每20小时轮换一次
        self.min_continuous_runtime_h: float = 8.0  # 最小连续运行时间（小时），避免频繁启停
        self._last_rotation_time: float = 0.0  # 上次轮换时间（小时计数）

    # ------------------------------
    # 内部：分组辅助函数
    # ------------------------------
    def _get_unit_group(self, unit_id: int) -> int:
        """获取电解槽所属的组号（0-3）。"""
        if not (0 <= unit_id < self.num_units):
            raise ValueError(f"单元ID {unit_id} 超出范围 [0, {self.num_units})")
        return unit_id // self.units_per_group
    
    def _get_group_units(self, group_id: int) -> Sequence[int]:
        """获取指定组的所有电解槽ID列表。"""
        if not (0 <= group_id < self.num_groups):
            raise ValueError(f"组ID {group_id} 超出范围 [0, {self.num_groups})")
        start = group_id * self.units_per_group
        end = start + self.units_per_group
        return list(range(start, end))
    
    # ------------------------------
    # 内部：电解槽选择（渐进式循环轮换策略）
    # ------------------------------
    def _select_units_for_rotation(
        self, num_units_needed: int, current_online: Optional[Sequence[int]] = None,
        current_time_h: float = 0.0
    ) -> Tuple[Sequence[int], Sequence[int]]:
        """
        根据渐进式循环轮换策略选择需要开机/关机的电解槽。
        
        策略：
        1. 根据能源限制确定可同时运行的最大槽数k
        2. 每次只切换1台电解槽（每rotation_interval_h小时）
        3. 停运当前运行时间最长的一台，启动待机时间最长的一台
        4. 设置最小连续运行时间约束，避免频繁启停
        
        参数:
            num_units_needed: 需要开机的槽数量（根据功率需求确定）
            current_online: 当前在线的槽ID列表（可选）
            current_time_h: 当前时间（小时计数，用于判断是否到达轮换时间）
        
        返回:
            (units_to_online: Sequence[int], units_to_offline: Sequence[int])
        """
        if not self.enable_rotation or self.num_units == 0:
            # 如果不启用轮换或没有槽，返回简单的选择
            if num_units_needed == 0:
                return [], list(range(self.num_units)) if current_online else []
            return list(range(min(num_units_needed, self.num_units))), []
        
        current_online_set = set(current_online) if current_online else set()
        current_offline_set = set(range(self.num_units)) - current_online_set
        
        # 如果不需要任何槽在线，全部关机
        if num_units_needed == 0:
            return [], list(current_online_set)
        
        # 如果需要的槽数等于当前在线数，且没有到达轮换时间，不进行轮换
        if len(current_online_set) == num_units_needed:
            # 检查是否到达轮换时间
            time_since_last_rotation = current_time_h - self._last_rotation_time
            if time_since_last_rotation < self.rotation_interval_h:
                # 未到达轮换时间，不进行轮换，但返回当前在线的所有槽（用于状态更新）
                return list(current_online_set), []
            # 到达轮换时间，执行渐进式轮换（只切换1台）
            return self._progressive_rotation(current_online_set, current_offline_set, num_units_needed, current_time_h)
        
        # 如果需要改变在线槽数，先调整到目标数量
        if len(current_online_set) < num_units_needed:
            # 需要增加槽数：从待机槽中选择待机时间最长的
            num_to_add = num_units_needed - len(current_online_set)
            offline_sorted = sorted(
                list(current_offline_set),
                key=lambda uid: self.unit_states[uid]['total_idle_h'],
                reverse=True  # 待机时间最长的优先
            )
            units_to_online = offline_sorted[:num_to_add]
            return units_to_online, []
        
        else:  # len(current_online_set) > num_units_needed
            # 需要减少槽数：从在线槽中选择运行时间最长的
            num_to_remove = len(current_online_set) - num_units_needed
            online_sorted = sorted(
                list(current_online_set),
                key=lambda uid: self.unit_states[uid]['total_runtime_h'],
                reverse=True  # 运行时间最长的优先
            )
            units_to_offline = online_sorted[:num_to_remove]
            return [], units_to_offline
    
    def _progressive_rotation(
        self, current_online_set: set, current_offline_set: set,
        num_units_needed: int, current_time_h: float
    ) -> Tuple[Sequence[int], Sequence[int]]:
        """
        执行渐进式轮换：每次只切换1台电解槽。
        
        策略：
        - 停运当前运行时间最长且满足最小连续运行时间的槽
        - 启动待机时间最长且满足最小连续待机时间的槽
        """
        units_to_online = []
        units_to_offline = []
        
        # 从在线槽中选择可以停机的槽（运行时间最长且满足最小连续运行时间）
        online_candidates = []
        for uid in current_online_set:
            continuous_runtime = self.unit_states[uid]['continuous_runtime_h']
            if continuous_runtime >= self.min_continuous_runtime_h:
                online_candidates.append(uid)
        
        # 从待机槽中选择可以开机的槽（待机时间最长）
        offline_candidates = list(current_offline_set)
        
        # 如果在线槽数已达到需求，执行1对1轮换
        if len(current_online_set) == num_units_needed:
            # 检查是否有满足最小连续运行时间的在线槽可以停机
            if len(online_candidates) > 0 and len(offline_candidates) > 0:
                # 选择运行时间最长的在线槽停机
                unit_to_offline = max(
                    online_candidates,
                    key=lambda uid: self.unit_states[uid]['total_runtime_h']
                )
                # 选择待机时间最长的待机槽开机
                unit_to_online = max(
                    offline_candidates,
                    key=lambda uid: self.unit_states[uid]['total_idle_h']
                )
                units_to_offline = [unit_to_offline]
                units_to_online = [unit_to_online]
                # 更新轮换时间
                self._last_rotation_time = current_time_h
            # 如果没有满足最小连续运行时间的槽，不进行轮换（等待更长时间）
        
        return units_to_online, units_to_offline
    
    def _update_unit_states(
        self,
        current_online_all: Sequence[int],
        runtime_hours: float = 1.0
    ) -> None:
        """
        更新电解槽状态（累计运行时间、待机时间、连续运行时间、开关次数、单次关机时长等）。
        
        参数:
            current_online_all: 当前在线的所有槽ID列表（不是只包含新开机的槽）
            runtime_hours: 本次运行时长（小时，默认1小时）
        """
        prev_online = getattr(self, '_prev_online_units', set())
        current_online_set = set(current_online_all)
        current_time_h = getattr(self, '_current_time_h', 0.0)
        runtime_minutes = runtime_hours * 60.0  # 转换为分钟
        
        # 更新所有槽的状态
        for unit_id in range(self.num_units):
            state = self.unit_states[unit_id]
            
            if unit_id in current_online_set:
                # 当前在线
                if unit_id in prev_online:
                    # 继续运行：增加累计运行时间和连续运行时间
                    state['total_runtime_h'] += runtime_hours
                    state['continuous_runtime_h'] += runtime_hours
                    state['continuous_idle_h'] = 0.0  # 重置连续待机时间
                    # 重置单次关机时长（已开机）
                    state['current_shutdown_duration_min'] = 0.0
                    state['last_shutdown_start_time_h'] = None
                else:
                    # 新开机：增加开关次数，初始化连续运行时间
                    state['switch_count'] += 1
                    state['total_runtime_h'] += runtime_hours
                    state['continuous_runtime_h'] = runtime_hours
                    state['continuous_idle_h'] = 0.0
                    state['last_switch_time'] = current_time_h
                    # 重置单次关机时长（已开机）
                    state['current_shutdown_duration_min'] = 0.0
                    state['last_shutdown_start_time_h'] = None
            else:
                # 当前待机
                if unit_id in prev_online:
                    # 刚关机：增加开关次数，初始化连续待机时间，记录关机开始时间
                    state['switch_count'] += 1
                    state['continuous_runtime_h'] = 0.0  # 重置连续运行时间
                    state['continuous_idle_h'] = runtime_hours
                    state['last_switch_time'] = current_time_h
                    # 记录关机开始时间
                    state['last_shutdown_start_time_h'] = current_time_h
                    state['current_shutdown_duration_min'] = runtime_minutes
                else:
                    # 继续待机：增加累计待机时间和连续待机时间
                    state['total_idle_h'] += runtime_hours
                    state['continuous_idle_h'] += runtime_hours
                    state['continuous_runtime_h'] = 0.0  # 重置连续运行时间
                    # 更新单次关机时长
                    if state['last_shutdown_start_time_h'] is not None:
                        # 从上次关机开始时间累计
                        elapsed_hours = current_time_h - state['last_shutdown_start_time_h'] + runtime_hours
                        state['current_shutdown_duration_min'] = elapsed_hours * 60.0
                    else:
                        # 如果没有记录关机开始时间，使用连续待机时间
                        state['current_shutdown_duration_min'] = state['continuous_idle_h'] * 60.0
                        state['last_shutdown_start_time_h'] = current_time_h - state['continuous_idle_h']
        
        # 更新组的状态（基于组内所有槽的状态）
        for group_id in range(self.num_groups):
            group_units = self._get_group_units(group_id)
            group_online_set = set(group_units) & current_online_set
            group_prev_online_set = set(group_units) & prev_online
            
            group_state = self.group_states[group_id]
            
            if len(group_online_set) == 0:
                # 组内所有槽都离线
                # 找到组内所有槽中最晚的关机开始时间（作为组的关机开始时间）
                group_shutdown_start = None
                for unit_id in group_units:
                    unit_shutdown_start = self.unit_states[unit_id]['last_shutdown_start_time_h']
                    if unit_shutdown_start is not None:
                        if group_shutdown_start is None or unit_shutdown_start > group_shutdown_start:
                            # 使用最晚的关机开始时间（即最后一个槽关机的时间）
                            group_shutdown_start = unit_shutdown_start
                
                if group_shutdown_start is not None:
                    # 有记录的关机开始时间，计算累计时长
                    if group_state['last_shutdown_start_time_h'] is None or group_state['last_shutdown_start_time_h'] != group_shutdown_start:
                        # 更新组的关机开始时间
                        group_state['last_shutdown_start_time_h'] = group_shutdown_start
                    elapsed_hours = current_time_h - group_state['last_shutdown_start_time_h'] + runtime_hours
                    group_state['current_shutdown_duration_min'] = elapsed_hours * 60.0
                else:
                    # 如果没有找到任何槽的关机开始时间（初始状态），使用当前时间
                    if group_state['last_shutdown_start_time_h'] is None:
                        group_state['last_shutdown_start_time_h'] = current_time_h
                        group_state['current_shutdown_duration_min'] = runtime_minutes
                    else:
                        # 继续累计
                        elapsed_hours = current_time_h - group_state['last_shutdown_start_time_h'] + runtime_hours
                        group_state['current_shutdown_duration_min'] = elapsed_hours * 60.0
            else:
                # 组内至少有一个槽在线：重置组关机时长
                group_state['current_shutdown_duration_min'] = 0.0
                group_state['last_shutdown_start_time_h'] = None
        
        # 记录当前在线槽（用于下次判断是否是新开机）
        self._prev_online_units = current_online_set
    
    def reset_unit_states(self) -> None:
        """重置所有电解槽的状态（用于重新开始计算）。"""
        for unit_id in range(self.num_units):
            self.unit_states[unit_id] = {
                'total_runtime_h': 0.0,
                'total_idle_h': 0.0,
                'switch_count': 0,
                'last_switch_time': None,
                'continuous_runtime_h': 0.0,
                'continuous_idle_h': 0.0,
                'current_shutdown_duration_min': 0.0,
                'last_shutdown_start_time_h': None,
            }
        for group_id in range(self.num_groups):
            self.group_states[group_id] = {
                'current_shutdown_duration_min': 0.0,
                'last_shutdown_start_time_h': None,
            }
        self._prev_online_units = set()
        self._last_rotation_time = 0.0
        self._current_time_h = 0.0
    
    def get_unit_states_summary(self) -> pd.DataFrame:
        """返回所有电解槽状态的汇总 DataFrame。"""
        data = []
        for unit_id in range(self.num_units):
            state = self.unit_states[unit_id]
            group_id = self._get_unit_group(unit_id)
            data.append({
                'unit_id': unit_id,
                'group_id': group_id,
                'total_runtime_h': state['total_runtime_h'],
                'total_idle_h': state.get('total_idle_h', 0.0),
                'switch_count': state['switch_count'],
                'continuous_runtime_h': state.get('continuous_runtime_h', 0.0),
                'continuous_idle_h': state.get('continuous_idle_h', 0.0),
                'current_shutdown_duration_min': state.get('current_shutdown_duration_min', 0.0),
            })
        return pd.DataFrame(data)
    
    def get_group_states_summary(self) -> pd.DataFrame:
        """返回所有电解槽组状态的汇总 DataFrame。"""
        data = []
        for group_id in range(self.num_groups):
            state = self.group_states[group_id]
            group_units = self._get_group_units(group_id)
            data.append({
                'group_id': group_id,
                'units_in_group': group_units,
                'current_shutdown_duration_min': state.get('current_shutdown_duration_min', 0.0),
            })
        return pd.DataFrame(data)
    
    # ------------------------------
    # 内部：功率分配（单点）
    # ------------------------------
    def _dispatch_power_single(
        self, total_power_kw: float, current_online_units: Optional[Sequence[int]] = None,
        current_time_h: float = 0.0
    ) -> Tuple[int, float, float, float, Sequence[int]]:
        """
        根据工厂总功率进行快速功率分配（支持轮换策略）。

        返回 (num_online, per_unit_power_kw, used_power_kw, curtailed_power_kw, online_unit_ids)。

        规则要点：
        - total_power < optimal -> 不开机，全部计为弃功率。
        - total_power / N ≥ optimal -> 全开机均分，单槽功率上限为 p_max，超出部分弃功率。
        - 否则 -> 选择 `n_on = floor(total_power / optimal)`（下限 1，上限 N），
                  保证单槽平均功率尽量 ≥ optimal 且尽量接近；再裁剪至 p_max。
        - 使用轮换策略选择具体哪些槽在线。
        """
        N = self.num_units
        p_opt = self.optimal_power_kw
        p_max = self.per_unit_power_max_kw

        P = float(total_power_kw)
        if P <= 0 or N == 0:
            return 0, 0.0, 0.0, max(0.0, P), []

        # 低于最优功率：不开机，全部弃功率
        if P < p_opt:
            return 0, 0.0, 0.0, P, []

        # 均分判定：若均分后 ≥ 最优功率 -> 全开机
        if (P / N) >= p_opt:
            per_unit = min(P / N, p_max)
            used = per_unit * N
            curtailed = max(0.0, P - used)
            # 使用轮换策略选择槽
            units_to_online, units_to_offline = self._select_units_for_rotation(N, current_online_units, current_time_h)
            # 计算最终在线的槽：当前在线 + 新开机 - 新关机
            current_online_set = set(current_online_units) if current_online_units else set()
            final_online = (current_online_set | set(units_to_online)) - set(units_to_offline)
            return N, per_unit, used, curtailed, list(final_online)

        # 否则：选取尽可能少的开机台数，使 per_unit ≥ p_opt 且尽量接近 p_opt
        n_on = int(np.clip(math.floor(P / p_opt), 1, N))
        per_unit = P / n_on
        if per_unit > p_max:
            # 若单台超上限，需要增开机台数以满足上限
            n_on = int(np.clip(math.ceil(P / p_max), 1, N))
            per_unit = min(P / n_on, p_max)
        used = per_unit * n_on
        curtailed = max(0.0, P - used)
        # 使用轮换策略选择槽
        units_to_online, units_to_offline = self._select_units_for_rotation(n_on, current_online_units, current_time_h)
        # 计算最终在线的槽：当前在线 + 新开机 - 新关机
        current_online_set = set(current_online_units) if current_online_units else set()
        final_online = (current_online_set | set(units_to_online)) - set(units_to_offline)
        return n_on, per_unit, used, curtailed, list(final_online)

    # ------------------------------
    # 内部：功率分配（向量化）
    # ------------------------------
    def _dispatch_power_array(
        self, total_power: Union[np.ndarray, pd.Series]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        向量化功率分配。输入为 ndarray 或 Series（单位：kW）。
        返回 (num_online_array[int], per_unit_power_kw[float], used_power_kw[float], curtailed_kw[float])。
        """
        N = self.num_units
        p_opt = self.optimal_power_kw
        p_max = self.per_unit_power_max_kw

        P = np.asarray(total_power, dtype=float)
        n = P.shape[0]

        num_online = np.zeros(n, dtype=np.int64)
        per_unit = np.zeros(n, dtype=float)
        used = np.zeros(n, dtype=float)
        curtailed = np.zeros(n, dtype=float)

        if N == 0:
            curtailed[:] = np.maximum(P, 0.0)
            return num_online, per_unit, used, curtailed

        # 情形 A：P <= 0 -> 全部弃功率
        mask_le0 = P <= 0.0
        if np.any(mask_le0):
            curtailed[mask_le0] = np.maximum(P[mask_le0], 0.0)

        # 情形 B：0 < P < p_opt -> 不开机，全部弃功率
        mask_low = (P > 0.0) & (P < p_opt)
        if np.any(mask_low):
            curtailed[mask_low] = P[mask_low]

        # 情形 C：P / N ≥ p_opt -> 全开机
        mask_full = (P / N) >= p_opt
        if np.any(mask_full):
            per_unit_full = np.minimum(P[mask_full] / N, p_max)
            used_full = per_unit_full * N
            num_online[mask_full] = N
            per_unit[mask_full] = per_unit_full
            used[mask_full] = used_full
            curtailed[mask_full] = np.maximum(P[mask_full] - used_full, 0.0)

        # 情形 D：剩余 -> 选择 floor(P/p_opt)，必要时由 p_max 约束修正
        mask_rest = ~(mask_le0 | mask_low | mask_full)
        if np.any(mask_rest):
            Pm = P[mask_rest]
            n_on = np.floor(Pm / p_opt).astype(np.int64)
            n_on = np.clip(n_on, 1, N)
            per_unit_rest = Pm / n_on

            # 若单台超过上限，用上限约束修正台数
            mask_over = per_unit_rest > p_max
            if np.any(mask_over):
                n_on_over = np.ceil(Pm[mask_over] / p_max).astype(np.int64)
                n_on_over = np.clip(n_on_over, 1, N)
                n_on[mask_over] = n_on_over
                per_unit_rest[mask_over] = np.minimum(Pm[mask_over] / n_on_over, p_max)

            used_rest = per_unit_rest * n_on
            num_online[mask_rest] = n_on
            per_unit[mask_rest] = per_unit_rest
            used[mask_rest] = used_rest
            curtailed[mask_rest] = np.maximum(Pm - used_rest, 0.0)

        return num_online, per_unit, used, curtailed

    # ------------------------------
    # 公开接口
    # ------------------------------
    def get_installation_summary(self) -> Dict[str, float]:
        """返回工厂装机与单槽关键参数汇总。"""
        return {
            "num_units": int(self.num_units),
            "rated_total_power_kw": float(self.rated_total_power_kw),
            "per_unit_power_min_kw": float(self.per_unit_power_min_kw),
            "per_unit_power_max_kw": float(self.per_unit_power_max_kw),
            "optimal_power_kw": float(self.optimal_power_kw),
            "optimal_sec_kwh_per_kg": float(self.optimal_sec_kwh_per_kg),
        }

    def analyze_power(
        self, total_power_kw: Union[float, Iterable[float], np.ndarray, pd.Series],
        enable_rotation: Optional[bool] = None,
        time_step_hours: float = 1.0
    ) -> Union[Dict[str, float], pd.DataFrame]:
        """
        对单点或批量总功率（kW）进行分析，输出开机台数、单台功率、能耗与产氢。

        - 单点输入：返回字典
        - 批量/Series：返回 DataFrame
        
        参数:
            enable_rotation: 是否启用轮换策略（None 时使用 self.enable_rotation）
            time_step_hours: 时间步长（小时），默认1.0小时
        """
        use_rotation = enable_rotation if enable_rotation is not None else self.enable_rotation
        
        if np.isscalar(total_power_kw):
            # 单点模式
            current_online = getattr(self, '_current_online_units', None)
            current_time = getattr(self, '_current_time_h', 0.0)
            n_on, p_unit, used, curtailed, online_units = self._dispatch_power_single(
                float(total_power_kw), current_online, current_time
            )
            
            # 更新槽状态
            if use_rotation:
                self._current_time_h = current_time
                # 传递所有当前在线的槽，而不是只传递新开机的槽
                self._update_unit_states(online_units, runtime_hours=time_step_hours)
                self._current_online_units = list(online_units)
                self._current_time_h += time_step_hours  # 时间推进
            
            if n_on > 0 and p_unit > 0:
                sec = float(self.electrolyzer.query_by_power_point(p_unit))
                h2 = used / sec if sec > 0 else 0.0
            else:
                sec = float("nan")
                h2 = 0.0
            
            result = {
                "total_power_kw": float(total_power_kw),
                "num_online": int(n_on),
                "per_unit_power_kw": float(p_unit),
                "sec_kwh_per_kg": float(sec),
                Cols.hydrogen_production: float(h2),
                "used_power_kw": float(used),
                "curtailed_power_kw": float(curtailed),
            }
            
            if use_rotation:
                result["online_unit_ids"] = online_units
            
            return result

        # 批量输入（需要逐时间步处理以支持轮换策略）
        P = np.asarray(list(total_power_kw), dtype=float)
        n = P.shape[0]
        
        if use_rotation:
            # 逐时间步处理（支持轮换策略）
            n_on = np.zeros(n, dtype=np.int64)
            p_unit = np.zeros(n, dtype=float)
            used = np.zeros(n, dtype=float)
            curtailed = np.zeros(n, dtype=float)
            sec = np.full(n, np.nan, dtype=float)
            online_unit_ids_list = []
            
            current_online = getattr(self, '_current_online_units', None)
            current_time = getattr(self, '_current_time_h', 0.0)
            
            for i in range(n):
                n_on_i, p_unit_i, used_i, curtailed_i, online_units_i = self._dispatch_power_single(
                    P[i], current_online, current_time
                )
                
                # 更新槽状态
                self._current_time_h = current_time
                # 传递所有当前在线的槽，而不是只传递新开机的槽
                self._update_unit_states(online_units_i, runtime_hours=time_step_hours)
                current_online = list(online_units_i)
                current_time += time_step_hours  # 时间推进
                
                n_on[i] = n_on_i
                p_unit[i] = p_unit_i
                used[i] = used_i
                curtailed[i] = curtailed_i
                online_unit_ids_list.append(online_units_i)
                
                if n_on_i > 0 and p_unit_i > 0:
                    sec[i] = float(self.electrolyzer.query_by_power_point(p_unit_i))
            
            self._current_online_units = current_online
            h2 = np.where(np.isfinite(sec) & (sec > 0), used / sec, 0.0)
            
            df = pd.DataFrame(
                {
                    "total_power_kw": P,
                    "num_online": n_on.astype(int),
                    "per_unit_power_kw": p_unit,
                    "sec_kwh_per_kg": sec,
                    Cols.hydrogen_production: h2,
                    "used_power_kw": used,
                    "curtailed_power_kw": curtailed,
                    "online_unit_ids": online_unit_ids_list,
                }
            )
        else:
            # 使用原有的向量化方法（不启用轮换）
            n_on, p_unit, used, curtailed = self._dispatch_power_array(P)
            # 对开机点批量查询能耗
            sec = np.full_like(P, np.nan, dtype=float)
            mask_on = n_on > 0
            if np.any(mask_on):
                sec_on = self.electrolyzer.query_by_power_array(p_unit[mask_on])
                sec[mask_on] = sec_on
            h2 = np.where(np.isfinite(sec) & (sec > 0), used / sec, 0.0)

            df = pd.DataFrame(
                {
                    "total_power_kw": P,
                    "num_online": n_on.astype(int),
                    "per_unit_power_kw": p_unit,
                    "sec_kwh_per_kg": sec,
                    Cols.hydrogen_production: h2,
                    "used_power_kw": used,
                    "curtailed_power_kw": curtailed,
                }
            )
        
        return df

    def analyze_power_with_decay(
        self,
        total_power_kw: Union[float, Iterable[float], np.ndarray, pd.Series],
        *,
        years_elapsed: float,
        return_metadata: bool = False,
        enable_rotation: Optional[bool] = None,
        time_step_hours: float = 1.0,
    ) -> Union[Dict[str, float], pd.DataFrame]:
        """
        在 analyze_power 的基础上考虑退化：比能耗按 f=1+decay_rate*years_elapsed 放大，产氢按放大后的能耗计算。

        - 单点输入：返回字典，键与 analyze_power 一致；当 return_metadata=True 时额外返回 years_elapsed 与 sec_increase_factor。
        - 批量输入：返回 DataFrame，列与 analyze_power 一致；当 return_metadata=True 时额外两列 years_elapsed 与 sec_increase_factor。
        """
        y = float(years_elapsed)
        if not np.isfinite(y):
            y = 0.0
        if y < 0:
            y = 0.0
        f = 1.0 + float(self.decay_rate) * y

        # 单点模式
        if np.isscalar(total_power_kw):
            base = self.analyze_power(float(total_power_kw), enable_rotation=enable_rotation, time_step_hours=time_step_hours)  # type: ignore[assignment]
            # base 为 dict
            result: Dict[str, float] = dict(base)  # shallow copy
            sec0 = result.get("sec_kwh_per_kg", float("nan"))
            used = result.get("used_power_kw", 0.0)
            num_on = int(result.get("num_online", 0))
            if num_on > 0 and np.isfinite(sec0):
                sec = float(sec0) * f
                h2 = used / sec if sec > 0 else 0.0
                result["sec_kwh_per_kg"] = float(sec)
                result[Cols.hydrogen_production] = float(h2)
            # 若不在线，保持 sec 为 NaN、h2 为 0
            if return_metadata:
                result["years_elapsed"] = float(y)
                result["sec_increase_factor"] = float(f)
            return result

        # 批量模式
        df = self.analyze_power(total_power_kw, enable_rotation=enable_rotation, time_step_hours=time_step_hours)  # type: ignore[assignment]
        # df 为 DataFrame
        df = df.copy()
        # 放大能耗
        df["sec_kwh_per_kg"] = df["sec_kwh_per_kg"] * f
        # 重新计算产氢（仅对有效 sec）
        sec_series = df["sec_kwh_per_kg"].to_numpy()
        used_series = df["used_power_kw"].to_numpy()
        df[Cols.hydrogen_production] = np.where(np.isfinite(sec_series) & (sec_series > 0.0), used_series / sec_series, 0.0)
        if return_metadata:
            df["years_elapsed"] = y
            df["sec_increase_factor"] = f
        return df

    def compute_single(self, total_power_kw: float) -> Dict[str, float]:
        """单点简化接口（等价于 analyze_power 的单点模式）。"""
        return self.analyze_power(float(total_power_kw))  # type: ignore[return-value]

    def compute_batch(self, total_power_series: Union[np.ndarray, pd.Series, Iterable[float]]) -> pd.DataFrame:
        """批量简化接口（等价于 analyze_power 的批量模式）。"""
        return self.analyze_power(total_power_series).fillna(0)  # type: ignore[return-value]

    def compute_single_with_decay(
        self,
        total_power_kw: float,
        *,
        years_elapsed: float,
        return_metadata: bool = False,
    ) -> Dict[str, float]:
        """单点简化接口（考虑退化，等价于 analyze_power_with_decay 的单点模式）。"""
        return self.analyze_power_with_decay(float(total_power_kw), years_elapsed=years_elapsed, return_metadata=return_metadata)  # type: ignore[return-value]

    def compute_batch_with_decay(
        self,
        total_power_series: Union[np.ndarray, pd.Series, Iterable[float]],
        *,
        years_elapsed: float,
        return_metadata: bool = False,
        enable_rotation: Optional[bool] = None,
        time_step_hours: float = 1.0,
    ) -> pd.DataFrame:
        """批量简化接口（考虑退化，等价于 analyze_power_with_decay 的批量模式）。"""
        return self.analyze_power_with_decay(
            total_power_series, 
            years_elapsed=years_elapsed, 
            return_metadata=return_metadata,
            enable_rotation=enable_rotation,
            time_step_hours=time_step_hours
        ).fillna(0)  # type: ignore[return-value]

    def compute_life_cycle_renewable(
        self,
        df_renewable,
        enable_rotation: Optional[bool] = None,
        time_step_hours: float = 1.0,
    ):
        """
        基于全年（月/日/小时级）可再生能源时间序列，按年考虑电解槽退化对能耗与产氢的影响，
        对每个自然年分别调用 `compute_batch_with_decay` 进行批量计算，并拼接全年结果。

        参数
        - df_renewable: pd.DataFrame
          需包含以下列（引用外部常量名 `Cols.*`）：
          - `Cols.date_time`: pandas datetime 类型，时间戳；建议已按时间排序且去重。
          - `Cols.renewable`: float，可再生功率时间序列（单位：kW）。

        处理逻辑
        - 以数据首条记录所在年份为“第 1 年”，随后逐年递增（第 n 年 -> years_elapsed = n）。
        - 对每个年份子集，调用 `compute_batch_with_decay(..., years_elapsed=year)`，保持分配逻辑不变，
          仅扩大比能耗并据此重算产氢。
        - 将各年份结果按年份顺序拼接；最终把原始 `date_time` 列复制回结果，便于后续按时间轴对齐。

        返回
        - pd.DataFrame，与 `compute_batch_with_decay` 列结构一致，并包含一列与输入等长的 `Cols.date_time`。

        关键假设与注意事项
        - 假设退化对所有功率点的比能耗等比例放大，功率分配边界与最优点不变。
        - 依赖行顺序一致性：结果与输入逐年拼接后再覆盖 `date_time` 列，默认要求输入已按时间排序。
          若上游对索引/顺序做过变更，请在外部确保顺序一致或重建索引以避免错位。
        """
        
        df_renewable = df_renewable.copy()
        df_renewable[Cols.year] = df_renewable[Cols.date_time].dt.year-df_renewable.iloc[0][Cols.date_time].year+1

        # 辅助函数：计算某一年份距离上一次翻新过去了多久（years_elapsed）
        # 逻辑：years_elapsed = year - (小于 year 的最大翻新年份，若无则为 0)
        # 若 year 本身是翻新年，则视为翻新后的第 0 年（或按业务定义，如果翻新发生在年末，则当年是衰减最严重的年份？
        # 这里沿用旧代码 "year % refurbishment_year" 的逻辑：6 % 6 = 0，即第 6 年是新设备。
        # 因此我们寻找的是 "小于等于 year 的最大翻新年份" 作为扣减基准？
        # 旧逻辑：year=1 -> 1; year=5 -> 5; year=6 -> 0.
        # 新逻辑：refurb_years=[6, 12]
        # year=1: max(0) = 0 -> elapsed=1
        # year=6: max(0, 6) = 6 -> elapsed=0.
        # 结果一致。
        
        # 预计算每年的 elapsed
        all_years = df_renewable[Cols.year].sort_values().unique()
        year_map = {}
        # 为了高效查询，这里 years 较少，直接遍历即可
        refurb_set = set(self.refurbishment_years)
        
        for y in all_years:
            # 找到小于等于 y 的最大翻新年份（含0）
            # 注意：如果 y 在 refurbishment_years 中，则 elapsed 应该重置为 0
            # 我们构造一个包含 0 和所有 <= y 的翻新年的列表，取最大值
            valid_refurbs = [0] + [ry for ry in self.refurbishment_years if ry <= y]
            base_year = max(valid_refurbs)
            year_map[y] = y - base_year

        # 重置槽状态（开始新的生命周期计算，之后状态连续传递）
        use_rotation = enable_rotation if enable_rotation is not None else self.enable_rotation
        if use_rotation:
            self.reset_unit_states()
        
        # 逐年计算，状态连续传递（不每年重置，确保每个小时都按策略计算）
        df_res_list = []
        current_time_offset = 0.0  # 时间偏移量，确保逐年计算时时间连续
        for year in all_years:
            year_data = self.compute_batch_with_decay(
                df_renewable[df_renewable[Cols.year] == year][Cols.renewable],
                years_elapsed=year_map[year],
                enable_rotation=use_rotation,
                time_step_hours=time_step_hours
            )
            df_res_list.append(year_data)
            # 更新时间偏移量（每年计算后，时间应该继续累加）
            if use_rotation:
                year_hours = len(df_renewable[df_renewable[Cols.year] == year])
                current_time_offset += year_hours
                # 确保下一年的计算从正确的时间开始
                if hasattr(self, '_current_time_h'):
                    # 时间已经在 analyze_power 中更新，这里只需要确保连续性
                    pass
        
        df_res = pd.concat(df_res_list).reset_index()
        df_res[Cols.date_time] = df_renewable[Cols.date_time]
        return df_res

    def characteristics(self, step_kw: Optional[float] = None) -> pd.DataFrame:
        """
        返回工厂从 0 到最大总功率（`num_units * per_unit_power_max_kw`）的特性曲线：
        - total_power_kw, num_online, per_unit_power_kw, sec_kwh_per_kg, hydrogen_production, used_power_kw, curtailed_power_kw

        若 `step_kw` 未指定，将参考单槽功率曲线的典型步长（若可推断），否则使用 1.0 kW。
        """
        total_max = float(self.num_units) * float(self.per_unit_power_max_kw)
        if total_max <= 0:
            return pd.DataFrame(
                {
                    "total_power_kw": np.zeros(1, dtype=float),
                    "num_online": np.zeros(1, dtype=int),
                    "per_unit_power_kw": np.zeros(1, dtype=float),
                    "sec_kwh_per_kg": np.array([np.nan]),
                    Cols.hydrogen_production: np.zeros(1, dtype=float),
                    "used_power_kw": np.zeros(1, dtype=float),
                    "curtailed_power_kw": np.zeros(1, dtype=float),
                }
            )

        if step_kw is None or float(step_kw) <= 0:
            # 尝试从单槽功率曲线中推断步长（若来自均匀网格，diff 具有代表性）
            p, _ = self.electrolyzer.get_power_energy_cost_curve(step=None)
            diffs = np.diff(p)
            diffs = diffs[np.isfinite(diffs) & (diffs > 1e-12)]
            step = float(np.median(diffs)) if diffs.size > 0 else 1.0
        else:
            step = float(step_kw)

        n = int(math.floor(total_max / step)) + 1
        grid = np.linspace(0.0, step * (n - 1), num=n, dtype=float)
        if grid[-1] < total_max - 1e-12:
            grid = np.concatenate((grid, [total_max]))

        return self.compute_batch(grid)

    # ------------------------------
    # 新增：储氢与需求调度相关方法
    # ------------------------------
    def _align_demand_series(self, index: Union[pd.Index, Sequence[pd.Timestamp]], demand_kg_per_h: Union[float, int, Sequence[float], np.ndarray, pd.Series]) -> np.ndarray:
        """
        将需求输入对齐到与可再生时间序列相同的长度与顺序。

        支持的 `demand_kg_per_h` 类型：
        - 标量（float/int）：视为常量需求。
        - 长度为 12 的序列/数组：按“月份”展开（每个自然月内的每小时需求相同）。
        - 长度为 24 的序列/数组：按 24 小时轮询展开。
        - 与 index 同长度的数组/Series：直接使用（若为 Series 则按 index 对齐排序）。

        返回
        - ndarray[float]，长度与 index 相同。
        """
        n = len(index)
        # 标量：常量需求
        if np.isscalar(demand_kg_per_h):
            val = float(demand_kg_per_h)
            return np.full(n, val, dtype=float)

        # Series：按 index 对齐（如可对齐则重排，否则按顺序取值）
        if isinstance(demand_kg_per_h, pd.Series):
            s = demand_kg_per_h
            try:
                s = s.reindex(index)
            except Exception:
                s = s.reset_index(drop=True)
            arr = s.to_numpy(dtype=float)
            if arr.shape[0] != n:
                raise ValueError("Demand series length mismatch with renewable index")
            return arr

        # 一般序列/数组
        arr = np.asarray(demand_kg_per_h, dtype=float)
        if arr.ndim != 1:
            raise ValueError("demand_kg_per_h must be a 1-D sequence")
        # 12 点月度轮廓 -> 按月份映射
        if arr.size == 12:
            try:
                idx = pd.DatetimeIndex(index)
            except Exception:
                raise ValueError("Monthly demand (length 12) requires a datetime index (Cols.date_time)")
            month_idx = idx.month - 1  # 0..11
            return arr[month_idx]
        if arr.size == 24 and n % 24 == 0:
            # 24 点日负荷轮廓 -> 循环展开
            reps = n // 24
            return np.tile(arr, reps)
        if arr.size == n:
            return arr
        raise ValueError("Demand length must be scalar, 12 (monthly), 24 (daily), or equal to renewable length")

    def compute_max_hourly_h2_kg(self) -> float:
        """
        估算“单小时最大可产氢量”（kg）。

        定义：以总功率上限 `num_units * per_unit_power_max_kw` 作为输入调用 `analyze_power`，
        取得对应小时的潜在产氢量（考虑单槽上限裁剪）。

        返回
        - float: 最大小时产氢量（kg/h）。
        """
        total_max = float(self.num_units) * float(self.per_unit_power_max_kw)
        if total_max <= 0:
            return 0.0
        base = self.analyze_power(total_max)
        return float(base.get("h2_kg_per_h", 0.0))

    def simulate_dispatch_with_storage_and_demand(
        self,
        df_renewable: pd.DataFrame,
        *,
        demand_kg_per_h: Union[float, int, Sequence[float], np.ndarray, pd.Series] = 0.0,
        use_life_cycle_decay: bool = True,
        overflow_policy: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        在给定储氢上下限与需求的约束下，执行逐时调度：
        - 当小时生产可优先满足当小时需求；
        - 不允许库存低于下限放电；不允许库存超过上限入库；
        - 对超储触发的溢出，提供两种策略："scale"（等比例缩减产氢）或 "curtail_all"（阻断剩余产氢并计入弃电）。

        参数
        - df_renewable: pd.DataFrame
          需包含列：
            - `Cols.date_time` (建议) 用于时序对齐与聚合；
            - `Cols.renewable` 可再生功率（kW）。
        - demand_kg_per_h: 标量、12 点月度轮廓（按月份展开、每月内逐小时恒定）、
                           24 点日负荷轮廓（按小时循环）、或与输入同长度的序列/Series（kg/h）。
                           使用月度轮廓（12 长度）时，需要提供 `Cols.date_time` 以按日历月份展开。
        - use_life_cycle_decay: 是否按自然年应用退化（与 `compute_life_cycle_renewable` 一致）。
        - overflow_policy: 可覆盖初始化时策略，"scale" 或 "curtail_all"。

        返回
        - pd.DataFrame：包含基础产能（无储氢约束）与调度后结果的逐时记录，关键列包括：
          - 基础：`Cols.total_power_kw`, `Cols.num_online_base`, `Cols.per_unit_power_kw_base`,
                  `Cols.sec_kwh_per_kg`, `Cols.h2_potential_kg`, `Cols.used_power_kw_base`, `Cols.curtailed_power_kw_base`
          - 需求/库存：`Cols.h2_demand_kg`, `Cols.h2_met_kg`, `Cols.h2_unmet_kg`,
                      `Cols.storage_h2_start_kg`, `Cols.storage_h2_end_kg`, `Cols.storage_h2_soc`
          - 调度后能量与产氢：`Cols.h2_produced_kg`, `Cols.h2_prod_to_demand_kg`, `Cols.h2_to_storage_kg`, `Cols.h2_overflow_kg`,
                            `Cols.used_power_kw`, `Cols.curtailment_solar`（如需，可外部另行汇总）、`Cols.curtailed_power_kw`
          - 策略：`Cols.alpha`, `Cols.overflow`
        """
        # 基础校验
        if Cols.renewable not in df_renewable.columns:
            raise ValueError(f"df_renewable must contain column {Cols.renewable}")

        # 选择溢出策略
        policy = (overflow_policy or self.overflow_policy).lower()
        if policy not in ("scale", "curtail_all"):
            raise ValueError("overflow_policy must be 'scale' or 'curtail_all'")

        # 预计算基础产能（向量化），并保留时间索引
        if use_life_cycle_decay:
            df_base = self.compute_life_cycle_renewable(df_renewable)
        else:
            df_base = self.compute_batch(df_renewable[Cols.renewable])
            if Cols.date_time in df_renewable.columns:
                df_base[Cols.date_time] = df_renewable[Cols.date_time].values

        n = len(df_base)
        index = df_renewable[Cols.date_time] if Cols.date_time in df_renewable.columns else pd.RangeIndex(n)

        # 若使用 12 长度的月度需求而缺少时间列，则给出明确错误
        if not np.isscalar(demand_kg_per_h):
            try:
                _arr_tmp = np.asarray(demand_kg_per_h, dtype=float)
            except Exception:
                _arr_tmp = None
            if _arr_tmp is not None and _arr_tmp.ndim == 1 and _arr_tmp.size == 12 and Cols.date_time not in df_renewable.columns:
                raise ValueError("Monthly demand (length 12) requires Cols.date_time to expand by calendar month")

        demand_arr = self._align_demand_series(index=index, demand_kg_per_h=demand_kg_per_h)

        # 读取基础产能数组（无储氢约束）
        P = df_renewable[Cols.renewable].to_numpy(dtype=float)
        # 兼容不同列名：优先使用标准潜在产氢列，若不存在则尝试 hydrogen_production 或 h2_kg_per_h
        if Cols.h2_potential_kg in df_base.columns:
            H_base = df_base[Cols.h2_potential_kg].to_numpy(dtype=float)
        elif hasattr(Cols, 'hydrogen_production') and Cols.hydrogen_production in df_base.columns:
            H_base = df_base[Cols.hydrogen_production].to_numpy(dtype=float)
        elif 'h2_kg_per_h' in df_base.columns:
            H_base = df_base['h2_kg_per_h'].to_numpy(dtype=float)
        else:
            raise KeyError("Base production DataFrame must contain potential hydrogen column")
        Used_base = df_base[Cols.used_power_kw_base].to_numpy(dtype=float)
        Curt_base = df_base[Cols.curtailment_solar] if Cols.curtailment_solar in df_base.columns else None
        if Curt_base is None and 'curtailed_power_kw' in df_base.columns:
            Curt_base = df_base['curtailed_power_kw']
        Curt_base = np.asarray(Curt_base, dtype=float)
        SEC = df_base[Cols.sec_kwh_per_kg].to_numpy(dtype=float)

        # 储氢参数（上下限为绝对值）
        capacity = float(self.storage_capacity_kg)
        L = capacity * float(self.storage_soc_min)
        U = capacity * float(self.storage_soc_max)
        S = np.zeros(n + 1, dtype=float)
        S[0] = np.clip(capacity * float(self.storage_soc_init), L, U) if capacity > 0 else 0.0

        # 结果数组预分配
        prod_to_demand = np.zeros(n, dtype=float)
        storage_to_demand = np.zeros(n, dtype=float)
        unmet = np.zeros(n, dtype=float)
        h2_to_storage = np.zeros(n, dtype=float)
        h2_overflow = np.zeros(n, dtype=float)
        h2_produced = np.zeros(n, dtype=float)
        used_dispatch = np.zeros(n, dtype=float)
        curtailed_dispatch = np.zeros(n, dtype=float)
        alpha = np.zeros(n, dtype=float)
        overflow_flag = np.zeros(n, dtype=bool)

        # 逐时扫描（仅常数次运算，性能开销低）
        for t in range(n):
            S_prev = S[t]
            D = demand_arr[t]
            H = H_base[t]
            used_b = Used_base[t]
            curt_b = Curt_base[t]

            if H <= 0.0:
                # 无生产能力：仅库存放电
                take_from_storage = max(min(D, max(S_prev - L, 0.0)), 0.0)
                storage_to_demand[t] = take_from_storage
                unmet[t] = max(D - take_from_storage, 0.0)
                S[t + 1] = S_prev - take_from_storage
                prod_to_demand[t] = 0.0
                h2_to_storage[t] = 0.0
                h2_overflow[t] = 0.0
                h2_produced[t] = 0.0
                alpha[t] = 0.0
                used_dispatch[t] = 0.0
                curtailed_dispatch[t] = P[t]  # 全部弃电
                overflow_flag[t] = False
                continue

            # 1) 生产优先满足即时需求
            p2d = min(D, H)
            prod_to_demand[t] = p2d
            D_rem = max(D - p2d, 0.0)

            # 2) 再由库存放电满足（不得低于下限）
            max_discharge = max(S_prev - L, 0.0)
            s2d = min(D_rem, max_discharge)
            storage_to_demand[t] = s2d
            unmet[t] = max(D_rem - s2d, 0.0)
            S_after_demand = S_prev - s2d

            # 3) 产能用于入库（不得超过上限）
            prod_remain = max(H - p2d, 0.0)
            headroom = max(U - S_after_demand, 0.0)

            if prod_remain <= headroom:
                # 全部入库，无需限产
                h2_to_storage[t] = prod_remain
                h2_overflow[t] = 0.0
                total_prod = p2d + prod_remain
                a = (total_prod / H) if H > 0 else 0.0
                alpha[t] = a
                h2_produced[t] = total_prod
                used_dispatch[t] = used_b * a
                curtailed_dispatch[t] = max(P[t] - used_dispatch[t], 0.0)
                overflow_flag[t] = False
                S[t + 1] = S_after_demand + prod_remain
            else:
                # 触发超储
                overflow_flag[t] = True
                if policy == "scale":
                    # 等比例缩减：产氢 = p2d + headroom
                    h2_to_storage[t] = headroom
                    total_prod = p2d + headroom
                    a = (total_prod / H) if H > 0 else 0.0
                    alpha[t] = a
                    h2_produced[t] = total_prod
                    used_dispatch[t] = used_b * a
                    # 以基础弃电 + 被缩减的用电差，得到调度后弃电
                    curtailed_dispatch[t] = max(curt_b + used_b * (1.0 - a), 0.0)
                    h2_overflow[t] = 0.0
                    S[t + 1] = S_after_demand + headroom
                else:
                    # 阻断剩余：仅生产 p2d，剩余功率弃电
                    h2_to_storage[t] = 0.0
                    total_prod = p2d
                    a = (total_prod / H) if H > 0 else 0.0
                    alpha[t] = a
                    h2_produced[t] = total_prod
                    used_dispatch[t] = used_b * a
                    curtailed_dispatch[t] = max(curt_b + used_b * (1.0 - a), 0.0)
                    h2_overflow[t] = 0.0
                    S[t + 1] = S_after_demand

        # 组装结果 DataFrame
        result = df_base.copy()
        # 输入与基础回写
        if Cols.date_time in df_renewable.columns and Cols.date_time not in result.columns:
            result[Cols.date_time] = df_renewable[Cols.date_time].values
        result[Cols.total_power_kw] = P

        # 需求与库存
        result[Cols.h2_demand_kg] = demand_arr
        result[Cols.h2_met_kg] = prod_to_demand + storage_to_demand
        result[Cols.h2_unmet_kg] = unmet
        result[Cols.storage_h2_start_kg] = S[:-1]
        result[Cols.storage_h2_end_kg] = S[1:]
        result[Cols.storage_h2_soc] = (S[1:] / capacity) if capacity > 0 else 0.0

        # 调度后能量与产氢
        result[Cols.h2_prod_to_demand_kg] = prod_to_demand
        result[Cols.h2_to_storage_kg] = h2_to_storage
        result[Cols.h2_overflow_kg] = h2_overflow
        result[Cols.h2_produced_kg] = h2_produced
        result[Cols.used_power_kw] = used_dispatch
        result[Cols.curtailed_power_kw] = curtailed_dispatch
        result[Cols.alpha] = alpha
        result[Cols.overflow] = overflow_flag

        return result

    def simulate_life_cycle_with_storage_and_demand(
        self,
        df_renewable: pd.DataFrame,
        *,
        demand_kg_per_h: Union[float, int, Sequence[float], np.ndarray, pd.Series] = 0.0,
        overflow_policy: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        生命周期版本的调度封装：
        - 按自然年对输入时间序列进行分组，应用 `simulate_dispatch_with_storage_and_demand`；
        - 每年内部沿用 `compute_life_cycle_renewable` 的退化规则（年数对翻新年取模）。

        注意：库存跨年延续，默认不在年初重置库存。
        """
        # 直接复用单次调用（compute_life_cycle_renewable 已经按年处理退化）
        return self.simulate_dispatch_with_storage_and_demand(
            df_renewable,
            demand_kg_per_h=demand_kg_per_h,
            use_life_cycle_decay=True,
            overflow_policy=overflow_policy,
        )

    def summarize_dispatch(self, df: pd.DataFrame, freq: str = "Y") -> pd.DataFrame:
        """
        对调度结果进行聚合汇总。

        参数
        - df: `simulate_dispatch_with_storage_and_demand` 的返回结果。
        - freq: 重采样频率（"Y"/"M"/"D"/"H" 等）。要求 `Cols.date_time` 存在且为 datetime 类型。

        返回
        - pd.DataFrame：按频率聚合的关键 KPI，包括：
          - 需求满足率、总缺口、总弃电、总用电、总产氢、平均 SEC（基于调度后的用电与产氢）、
            期末库存（末时刻），以及 unmet 的出现次数、最长连续时长、总计时长。
        """
        if Cols.date_time not in df.columns:
            raise ValueError(f"df must contain {Cols.date_time} for resampling")
        dfi = df.set_index(Cols.date_time)
        # 基本求和指标
        agg = dfi.resample(freq).agg({
            Cols.h2_demand_kg: 'sum',
            Cols.h2_met_kg: 'sum',
            Cols.h2_unmet_kg: 'sum',
            Cols.h2_produced_kg: 'sum',
            Cols.used_power_kw: 'sum',
            Cols.curtailed_power_kw: 'sum',
        })
        # 平均 SEC（仅在当期产氢>0 时计算）
        with np.errstate(divide='ignore', invalid='ignore'):
            avg_sec = agg[Cols.used_power_kw] / agg[Cols.h2_produced_kg]
            avg_sec = avg_sec.replace([np.inf, -np.inf], np.nan)
        agg[Cols.sec_kwh_per_kg] = avg_sec
        # 满足率
        with np.errstate(divide='ignore', invalid='ignore'):
            meet_rate = agg[Cols.h2_met_kg] / agg[Cols.h2_demand_kg]
            meet_rate = meet_rate.replace([np.inf, -np.inf], np.nan)
        agg['meet_rate'] = meet_rate
        # 期末库存（取最后一个时刻库存）
        end_storage = dfi[Cols.storage_h2_end_kg].resample(freq).last()
        agg[Cols.storage_h2_end_kg] = end_storage

        # unmet 指标
        unmet_positive = (dfi[Cols.h2_unmet_kg] > 0).astype(int)

        def _count_occurrences(x: pd.Series) -> int:
            # 出现次数 = 正到负的边沿计数：每次从 0->1 记 1 次
            arr = x.to_numpy()
            if arr.size == 0:
                return 0
            # 边沿：当前为1且前一时刻为0（或缺失）
            prev = np.concatenate(([0], arr[:-1]))
            return int(np.sum((arr == 1) & (prev == 0)))

        def _longest_streak(x: pd.Series) -> int:
            # 最长连续 1 的长度（小时）
            arr = x.to_numpy()
            if arr.size == 0:
                return 0
            # 计算连续段长度
            max_len = 0
            cur = 0
            for v in arr:
                if v == 1:
                    cur += 1
                    if cur > max_len:
                        max_len = cur
                else:
                    cur = 0
            return int(max_len)

        def _total_duration(x: pd.Series) -> int:
            # 总计时长（小时）= 1 的个数
            return int(x.sum())

        occ = unmet_positive.resample(freq).apply(_count_occurrences)
        streak = unmet_positive.resample(freq).apply(_longest_streak)
        dur = unmet_positive.resample(freq).apply(_total_duration)

        agg[Cols.unmet_occurrences] = occ
        agg[Cols.unmet_streak_max_h] = streak
        agg[Cols.unmet_duration_h] = dur
        return agg.reset_index()

