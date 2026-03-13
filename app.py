# ====================
# SIMULASI WATER TANK - MODSIM P4
# ====================

import numpy as np
from scipy.integrate import solve_ivp, trapezoid
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import math

# ====================
# 1. KONFIGURASI & SETUP
# ====================

@dataclass
class TankConfig:
    """Konfigurasi parameter water tank"""
    # Parameter Tank
    tank_radius: float = 2.0          # meter
    tank_height: float = 5.0          # meter
    initial_water_level: float = 0.0  # meter
    target_water_level: float = 4.5   # meter
    
    # Parameter Aliran
    inlet_flow_rate: float = 0.5      # m³/menit
    outlet_flow_rate: float = 0.3     # m³/menit
    
    # Parameter Fisika
    water_density: float = 1000.0     # kg/m³
    gravity: float = 9.81             # m/s²
    
    # Parameter Simulasi
    simulation_time: float = 120.0    # menit
    time_step: float = 1.0            # detik
    
    # Atribut yang dihitung
    tank_area: float = field(init=False, default=None)
    tank_volume: float = field(init=False, default=None)
    
    def __post_init__(self):
        """Validasi konfigurasi dan hitung atribut turunan"""
        self.tank_area = math.pi * self.tank_radius ** 2
        self.tank_volume = self.tank_area * self.tank_height
        
        if self.initial_water_level > self.tank_height:
            st.warning("Peringatan: Level air awal melebihi tinggi tank!")
        if self.target_water_level > self.tank_height:
            st.warning("Peringatan: Level air target melebihi tinggi tank!")
    
    def copy(self):
        """Buat salinan konfigurasi"""
        params = {k: v for k, v in self.__dict__.items() 
                  if k not in ['tank_area', 'tank_volume']}
        new_config = TankConfig(**params)
        return new_config
    
    def update_parameter(self, parameter_name: str, value: float):
        """Update satu parameter dan hitung ulang atribut turunan"""
        if parameter_name in self.__annotations__:
            setattr(self, parameter_name, value)
            self.__post_init__()
        else:
            raise ValueError(f"Parameter {parameter_name} tidak valid")


# ====================
# 2. MODEL FISIKA
# ====================

class PhysicsModel:
    """Model fisika untuk sistem water tank"""
    
    def __init__(self, config: TankConfig):
        self.config = config
    
    def calculate_tank_area(self) -> float:
        """Hitung luas penampang tank"""
        return math.pi * self.config.tank_radius ** 2
    
    def calculate_tank_volume(self) -> float:
        """Hitung volume total tank"""
        return self.calculate_tank_area() * self.config.tank_height
    
    def inlet_flow(self, water_level: float, is_filling: bool) -> float:
        """Hitung laju aliran masuk (m³/detik)"""
        if is_filling and water_level < self.config.tank_height:
            return self.config.inlet_flow_rate / 60.0  # konversi ke m³/detik
        return 0.0
    
    def outlet_flow(self, water_level: float, is_draining: bool) -> float:
        """Hitung laju aliran keluar (m³/detik)"""
        if is_draining and water_level > 0:
            # Flow rate tergantung tekanan hidrostatik
            pressure_factor = math.sqrt(water_level / self.config.tank_height) if water_level > 0 else 0
            return (self.config.outlet_flow_rate / 60.0) * pressure_factor
        return 0.0
    
    def calculate_fill_time(self) -> float:
        """Estimasi waktu pengisian (menit)"""
        if self.config.inlet_flow_rate <= 0:
            return float('inf')
        volume_needed = self.config.tank_area * (self.config.target_water_level - self.config.initial_water_level)
        return volume_needed / self.config.inlet_flow_rate
    
    def calculate_drain_time(self) -> float:
        """Estimasi waktu pengosongan (menit)"""
        if self.config.outlet_flow_rate <= 0:
            return float('inf')
        volume_current = self.config.tank_area * self.config.initial_water_level
        return volume_current / self.config.outlet_flow_rate


# ====================
# 3. SISTEM PERSAMAAN DIFERENSIAL
# ====================

class DifferentialEquations:
    """Sistem persamaan diferensial untuk simulasi water tank"""
    
    def __init__(self, physics_model: PhysicsModel):
        self.physics = physics_model
        self.config = physics_model.config
    
    def system_equations(self, t: float, y: np.ndarray, params: dict) -> np.ndarray:
        """
        Sistem persamaan diferensial:
        y = [water_level, volume]
        
        Returns:
        dy/dt = [dh/dt, dV/dt]
        """
        h, V = y
        
        # Parameters dari simulasi
        is_filling = params.get('is_filling', True)
        is_draining = params.get('is_draining', False)
        
        # 1. Flow rates
        Q_in = self.physics.inlet_flow(h, is_filling)
        Q_out = self.physics.outlet_flow(h, is_draining)
        
        # 2. Volume change rate
        dV_dt = Q_in - Q_out
        
        # 3. Water level change rate (dh/dt = dV/dt / Area)
        tank_area = self.physics.calculate_tank_area()
        dh_dt = dV_dt / tank_area if tank_area > 0 else 0.0
        
        # 4. Batasi level air (0 hingga tinggi tank)
        if h <= 0 and dh_dt < 0:
            dh_dt = 0.0
        if h >= self.config.tank_height and dh_dt > 0:
            dh_dt = 0.0
        
        return np.array([dh_dt, dV_dt])
    
    def get_initial_conditions(self) -> np.ndarray:
        """Kondisi awal sistem"""
        initial_volume = self.config.tank_area * self.config.initial_water_level
        return np.array([
            self.config.initial_water_level,  # water level (m)
            initial_volume                     # volume (m³)
        ])


# ====================
# 4. SIMULATOR UTAMA
# ====================

class WaterTankSimulator:
    """Simulator utama sistem water tank"""
    
    def __init__(self, config: TankConfig, is_filling: bool = True, is_draining: bool = False):
        self.config = config
        self.is_filling = is_filling
        self.is_draining = is_draining
        self.physics = PhysicsModel(config)
        self.equations = DifferentialEquations(self.physics)
        
        # Results storage
        self.time_history = None
        self.water_level_history = None
        self.volume_history = None
        self.flow_in_history = None
        self.flow_out_history = None
        self.results = None
    
    def run_simulation(self) -> Dict:
        """Jalankan simulasi"""
        
        # Setup time
        t_span = (0, self.config.simulation_time * 60)  # Convert to seconds
        t_eval = np.arange(0, self.config.simulation_time * 60, 
                          self.config.time_step)
        
        # Initial conditions
        y0 = self.equations.get_initial_conditions()
        
        # Parameters untuk ODE
        params = {
            'is_filling': self.is_filling,
            'is_draining': self.is_draining
        }
        
        # Solve ODE system
        solution = solve_ivp(
            fun=lambda t, y: self.equations.system_equations(t, y, params),
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-6,
            atol=1e-9,
            dense_output=True
        )
        
        # Store results
        self.time_history = solution.t / 60.0  # Convert to minutes
        self.water_level_history = solution.y[0]
        self.volume_history = solution.y[1]
        
        # Calculate flow histories
        self.flow_in_history = []
        self.flow_out_history = []
        for h in self.water_level_history:
            q_in = self.physics.inlet_flow(h, self.is_filling) * 60  # m³/menit
            q_out = self.physics.outlet_flow(h, self.is_draining) * 60  # m³/menit
            self.flow_in_history.append(q_in)
            self.flow_out_history.append(q_out)
        
        self.flow_in_history = np.array(self.flow_in_history)
        self.flow_out_history = np.array(self.flow_out_history)
        
        # Calculate metrics
        self.results = self._calculate_metrics()
        
        return self.results
    
    def _calculate_metrics(self) -> Dict:
        """Hitung metrik kinerja sistem"""
        if self.time_history is None:
            raise ValueError("Jalankan simulasi terlebih dahulu")
        
        # Waktu mencapai target
        target_indices = np.where(self.water_level_history >= self.config.target_water_level)[0]
        time_to_target = self.time_history[target_indices[0]] if len(target_indices) > 0 else None
        
        # Waktu tank penuh
        full_indices = np.where(self.water_level_history >= self.config.tank_height * 0.95)[0]
        time_to_full = self.time_history[full_indices[0]] if len(full_indices) > 0 else None
        
        # Waktu tank kosong
        empty_indices = np.where(self.water_level_history <= 0.1)[0]
        time_to_empty = self.time_history[empty_indices[0]] if len(empty_indices) > 0 else None
        
        metrics = {
            # Time metrics
            'time_to_target': time_to_target,
            'time_to_full': time_to_full,
            'time_to_empty': time_to_empty,
            
            # Level metrics
            'max_water_level': np.max(self.water_level_history),
            'min_water_level': np.min(self.water_level_history),
            'final_water_level': self.water_level_history[-1],
            'avg_water_level': np.mean(self.water_level_history),
            
            # Volume metrics
            'max_volume': np.max(self.volume_history),
            'final_volume': self.volume_history[-1],
            'tank_capacity': self.physics.calculate_tank_volume(),
            'fill_percentage': (self.water_level_history[-1] / self.config.tank_height) * 100,
            
            # Flow metrics - PERBAIKAN: gunakan scipy.integrate.trapezoid
            'total_water_in': trapezoid(self.flow_in_history, self.time_history),
            'total_water_out': trapezoid(self.flow_out_history, self.time_history),
            'net_water_change': self.volume_history[-1] - self.volume_history[0],
            
            # Efficiency
            'system_efficiency': self._calculate_efficiency()
        }
        
        return metrics
    
    def _calculate_efficiency(self) -> float:
        """Hitung efisiensi sistem"""
        if self.is_filling and not self.is_draining:
            # Efisiensi pengisian
            if self.flow_in_history.sum() > 0:
                return min((self.volume_history[-1] - self.volume_history[0]) / 
                          (self.flow_in_history.sum() * self.config.simulation_time / 60) * 100, 100.0)
        return 0.0


# ====================
# 5. VISUALISASI DENGAN PLOTLY
# ====================

class PlotlyVisualization:
    """Kelas untuk visualisasi hasil simulasi dengan Plotly"""
    
    @staticmethod
    def plot_water_level_profile(simulator: WaterTankSimulator):
        """Plot profil ketinggian air"""
        fig = go.Figure()
        
        time = simulator.time_history
        level = simulator.water_level_history
        config = simulator.config
        
        # Tambah garis level air
        fig.add_trace(go.Scatter(
            x=time, 
            y=level,
            mode='lines',
            name='Level Air',
            line=dict(color='blue', width=3),
            hovertemplate='Waktu: %{x:.1f} menit <br>Level: %{y:.2f} m<extra></extra>'
        ))
        
        # Tambah garis referensi
        fig.add_hline(y=config.target_water_level, line_dash="dash", 
                     line_color="green", opacity=0.7,
                     annotation_text=f"Target ({config.target_water_level} m)")
        
        fig.add_hline(y=config.tank_height, line_dash="dash", 
                     line_color="red", opacity=0.7,
                     annotation_text=f"Kapasitas Maks ({config.tank_height} m)")
        
        fig.add_hline(y=0, line_dash="solid", 
                     line_color="gray", opacity=0.5,
                     annotation_text="Dasar Tank")
        
        # Update layout
        fig.update_layout(
            title=dict(
                text='Profil Ketinggian Air dalam Tank',
                font=dict(size=20, family="Arial, sans-serif", color="darkblue")
            ),
            xaxis_title="Waktu (menit)",
            yaxis_title="Level Air (m)",
            hovermode="x unified",
            showlegend=True,
            height=500,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def plot_flow_rates(simulator: WaterTankSimulator):
        """Plot laju aliran masuk dan keluar"""
        fig = go.Figure()
        
        time = simulator.time_history
        
        # Flow In
        fig.add_trace(go.Scatter(
            x=time, 
            y=simulator.flow_in_history,
            mode='lines',
            name='Aliran Masuk',
            line=dict(color='green', width=2.5),
            hovertemplate='Waktu: %{x:.1f} menit <br>Flow In: %{y:.3f} m³/menit<extra></extra>'
        ))
        
        # Flow Out
        fig.add_trace(go.Scatter(
            x=time, 
            y=simulator.flow_out_history,
            mode='lines',
            name='Aliran Keluar',
            line=dict(color='red', width=2.5),
            hovertemplate='Waktu: %{x:.1f} menit <br>Flow Out: %{y:.3f} m³/menit<extra></extra>'
        ))
        
        # Net Flow
        net_flow = simulator.flow_in_history - simulator.flow_out_history
        fig.add_trace(go.Scatter(
            x=time, 
            y=net_flow,
            mode='lines',
            name='Aliran Netto',
            line=dict(color='blue', width=2, dash='dot'),
            hovertemplate='Waktu: %{x:.1f} menit <br>Net Flow: %{y:.3f} m³/menit<extra></extra>'
        ))
        
        fig.update_layout(
            title=dict(
                text='Laju Aliran Air',
                font=dict(size=18, family="Arial, sans-serif", color="darkblue")
            ),
            xaxis_title="Waktu (menit)",
            yaxis_title="Flow Rate (m³/menit)",
            hovermode="x unified",
            showlegend=True,
            height=400,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def plot_volume_profile(simulator: WaterTankSimulator):
        """Plot profil volume air"""
        fig = go.Figure()
        
        time = simulator.time_history
        volume = simulator.volume_history
        config = simulator.config
        
        # Volume
        fig.add_trace(go.Scatter(
            x=time, 
            y=volume,
            mode='lines',
            name='Volume Air',
            line=dict(color='purple', width=3),
            hovertemplate='Waktu: %{x:.1f} menit <br>Volume: %{y:.2f} m³<extra></extra>'
        ))
        
        # Tank capacity line
        fig.add_hline(y=config.tank_volume, line_dash="dash", 
                     line_color="red", opacity=0.7,
                     annotation_text=f"Kapasitas Tank ({config.tank_volume:.2f} m³)")
        
        fig.update_layout(
            title=dict(
                text='Profil Volume Air dalam Tank',
                font=dict(size=18, family="Arial, sans-serif", color="darkblue")
            ),
            xaxis_title="Waktu (menit)",
            yaxis_title="Volume (m³)",
            hovermode="x unified",
            showlegend=True,
            height=400,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def plot_tank_3d(simulator: WaterTankSimulator, current_time: float = None):
        """Visualisasi 3D tank dengan level air"""
        config = simulator.config
        
        # Get current water level
        if current_time is None:
            current_level = simulator.water_level_history[-1]
        else:
            time_idx = np.argmin(np.abs(simulator.time_history - current_time))
            current_level = simulator.water_level_history[time_idx]
        
        # Create cylinder for tank
        theta = np.linspace(0, 2*np.pi, 50)
        z_tank = np.linspace(0, config.tank_height, 20)
        theta_grid, z_grid = np.meshgrid(theta, z_tank)
        x_tank = config.tank_radius * np.cos(theta_grid)
        y_tank = config.tank_radius * np.sin(theta_grid)
        
        # Create cylinder for water
        z_water = np.linspace(0, current_level, 20)
        theta_grid_w, z_grid_w = np.meshgrid(theta, z_water)
        x_water = config.tank_radius * np.cos(theta_grid_w)
        y_water = config.tank_radius * np.sin(theta_grid_w)
        
        fig = go.Figure()
        
        # Tank outline (transparent)
        fig.add_trace(go.Surface(
            x=x_tank, y=y_tank, z=z_grid,
            opacity=0.1,
            colorscale=[[0, 'gray'], [1, 'gray']],
            showscale=False,
            name='Tank'
        ))
        
        # Water (blue)
        fig.add_trace(go.Surface(
            x=x_water, y=y_water, z=z_grid_w,
            opacity=0.8,
            colorscale=[[0, 'blue'], [1, 'lightblue']],
            showscale=False,
            name='Air'
        ))
        
        fig.update_layout(
            title=f"Visualisasi 3D Tank - Level: {current_level:.2f}m ({current_level/config.tank_height*100:.1f}%)",
            scene=dict(
                xaxis_title='X (m)',
                yaxis_title='Y (m)',
                zaxis_title='Height (m)',
                aspectmode='data'
            ),
            height=600,
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def plot_comparison_chart(simulators: List[WaterTankSimulator], 
                             labels: List[str]):
        """Plot perbandingan beberapa simulasi"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Perbandingan Level Air', 
                           'Perbandingan Volume',
                           'Perbandingan Flow Rate', 
                           'Perbandingan Metrik Kinerja'),
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        
        # Plot 1: Water level comparison
        for i, sim in enumerate(simulators):
            fig.add_trace(
                go.Scatter(
                    x=sim.time_history,
                    y=sim.water_level_history,
                    mode='lines',
                    name=labels[i],
                    line=dict(color=colors[i % len(colors)], width=2),
                    hovertemplate='Waktu: %{x:.1f} menit <br>Level: %{y:.2f}m<extra>' + labels[i] + '</extra>'
                ),
                row=1, col=1
            )
        
        # Plot 2: Volume comparison
        for i, sim in enumerate(simulators):
            fig.add_trace(
                go.Scatter(
                    x=sim.time_history,
                    y=sim.volume_history,
                    mode='lines',
                    name=labels[i],
                    line=dict(color=colors[i % len(colors)], width=2),
                    showlegend=False,
                    hovertemplate='Waktu: %{x:.1f} menit <br>Volume: %{y:.2f}m³<extra>' + labels[i] + '</extra>'
                ),
                row=1, col=2
            )
        
        # Plot 3: Flow rate comparison
        for i, sim in enumerate(simulators):
            net_flow = sim.flow_in_history - sim.flow_out_history
            fig.add_trace(
                go.Scatter(
                    x=sim.time_history,
                    y=net_flow,
                    mode='lines',
                    name=labels[i],
                    line=dict(color=colors[i % len(colors)], width=2),
                    showlegend=False,
                    hovertemplate='Waktu: %{x:.1f} menit <br>Net Flow: %{y:.3f}m³/menit<extra>' + labels[i] + '</extra>'
                ),
                row=2, col=1
            )
        
        # Plot 4: Metrics comparison (bar chart)
        metrics = ['time_to_target', 'final_water_level', 'fill_percentage', 'system_efficiency']
        metric_labels = ['Waktu ke Target (mnt)', 'Level Akhir (m)',
                        'Persentase Terisi (%)', 'Efisiensi (%)']
        
        for i, sim in enumerate(simulators):
            values = [sim.results[metric] if sim.results[metric] is not None else 0 for metric in metrics]
            
            fig.add_trace(
                go.Bar(
                    name=labels[i],
                    x=metric_labels,
                    y=values,
                    marker_color=colors[i % len(colors)],
                    opacity=0.7,
                    showlegend=False,
                    hovertemplate='Metrik: %{x} <br>Nilai: %{y:.2f}<extra>' + labels[i] + '</extra>'
                ),
                row=2, col=2
            )
        
        # Update layout
        fig.update_layout(
            height=800,
            showlegend=True,
            barmode='group',
            hovermode="closest",
            template="plotly_white"
        )
        
        # Update axis labels
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=1)
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=2)
        fig.update_xaxes(title_text="Waktu (menit)", row=2, col=1)
        fig.update_yaxes(title_text="Level Air (m)", row=1, col=1)
        fig.update_yaxes(title_text="Volume (m³)", row=1, col=2)
        fig.update_yaxes(title_text="Net Flow (m³/menit)", row=2, col=1)
        fig.update_yaxes(title_text="Nilai", row=2, col=2)
        
        return fig


# ====================
# 6. ANALISIS SENSITIVITAS
# ====================

class SensitivityAnalysis:
    """Analisis sensitivitas parameter"""
    
    @staticmethod
    def analyze_parameter_sensitivity(base_config: TankConfig,
                                     parameter_name: str,
                                     values: List[float],
                                     is_filling: bool = True,
                                     is_draining: bool = False) -> Dict:
        """
        Analisis sensitivitas untuk satu parameter
        """
        results = []
        
        for value in values:
            config = base_config.copy()
            config.update_parameter(parameter_name, value)
            
            simulator = WaterTankSimulator(config, is_filling, is_draining)
            metrics = simulator.run_simulation()
            
            results.append({
                'value': value,
                'simulator': simulator,
                'metrics': metrics
            })
        
        return {
            'parameter': parameter_name,
            'results': results
        }


# ====================
# 7. APLIKASI STREAMLIT
# ====================

def create_sidebar():
    """Buat sidebar untuk input parameter"""
    st.sidebar.title("⚙️ Parameter Tank")
    
    st.sidebar.subheader("📏 Dimensi Tank")
    tank_radius = st.sidebar.slider("Radius Tank (m)", 0.5, 5.0, 2.0, 0.1)
    tank_height = st.sidebar.slider("Tinggi Tank (m)", 1.0, 10.0, 5.0, 0.1)
    
    st.sidebar.subheader("💧 Level Air")
    initial_water_level = st.sidebar.slider("Level Air Awal (m)", 0.0, tank_height, 0.0, 0.1)
    target_water_level = st.sidebar.slider("Level Air Target (m)", 0.0, tank_height, 4.5, 0.1)
    
    st.sidebar.subheader("🔄 Aliran Air")
    inlet_flow_rate = st.sidebar.slider("Flow Rate Masuk (m³/menit)", 0.0, 5.0, 0.5, 0.1)
    outlet_flow_rate = st.sidebar.slider("Flow Rate Keluar (m³/menit)", 0.0, 5.0, 0.3, 0.1)
    
    st.sidebar.subheader("⏱️ Parameter Simulasi")
    simulation_time = st.sidebar.slider("Waktu Simulasi (menit)", 10, 300, 120, 10)
    
    st.sidebar.subheader("🎯 Mode Operasi")
    operation_mode = st.sidebar.radio(
        "Pilih Mode Operasi:",
        ["Pengisian Saja", "Pengosongan Saja", "Pengisian & Pengosongan"]
    )
    
    is_filling = operation_mode in ["Pengisian Saja", "Pengisian & Pengosongan"]
    is_draining = operation_mode in ["Pengosongan Saja", "Pengisian & Pengosongan"]
    
    # Buat konfigurasi
    config = TankConfig(
        tank_radius=tank_radius,
        tank_height=tank_height,
        initial_water_level=initial_water_level,
        target_water_level=target_water_level,
        inlet_flow_rate=inlet_flow_rate,
        outlet_flow_rate=outlet_flow_rate,
        simulation_time=float(simulation_time)
    )
    
    return config, is_filling, is_draining, operation_mode


def display_results(simulator, results):
    """Tampilkan hasil simulasi"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Waktu ke Target", 
                 f"{results['time_to_target']:.1f} menit" if results['time_to_target'] else "Tidak tercapai",
                 delta=None)
        st.metric("Level Air Maksimum", f"{results['max_water_level']:.2f} m")
    
    with col2:
        st.metric("Level Air Akhir", f"{results['final_water_level']:.2f} m")
        st.metric("Persentase Terisi", f"{results['fill_percentage']:.1f}%")
    
    with col3:
        st.metric("Volume Akhir", f"{results['final_volume']:.2f} m³")
        st.metric("Kapasitas Tank", f"{results['tank_capacity']:.2f} m³")
    
    with col4:
        st.metric("Total Air Masuk", f"{results['total_water_in']:.2f} m³")
        st.metric("Efisiensi Sistem", f"{results['system_efficiency']:.1f}%")


def main():
    """Aplikasi utama Streamlit"""
    st.set_page_config(
        page_title="Simulasi Water Tank",
        page_icon="💧",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Header
    st.title("💧 Simulasi Sistem Distribusi Air (Water Tank)")
    st.markdown("""
    Aplikasi ini mensimulasikan proses pengisian dan pengosongan water tank secara kontinu 
    menggunakan model fisika fluida. Sesuaikan parameter di sidebar dan lihat hasil simulasi secara real-time.
    """)
    
    # Sidebar untuk input parameter
    config, is_filling, is_draining, operation_mode = create_sidebar()
    
    # Tampilkan info mode operasi
    st.info(f"**Mode Operasi:** {operation_mode}")
    
    # Jalankan simulasi
    with st.spinner("Menjalankan simulasi..."):
        simulator = WaterTankSimulator(config, is_filling, is_draining)
        results = simulator.run_simulation()
    
    # Tampilkan hasil
    st.success("✅ Simulasi selesai!")
    display_results(simulator, results)
    
    # Tab untuk visualisasi
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Profil Level Air", 
        "🌊 Laju Aliran", 
        "📊 Volume Air", 
        "🔍 Analisis Sensitivitas", 
        "📋 Data"
    ])
    
    with tab1:
        st.subheader("Profil Ketinggian Air selama Simulasi")
        fig_temp = PlotlyVisualization.plot_water_level_profile(simulator)
        st.plotly_chart(fig_temp, use_container_width=True)
        
        # Visualisasi 3D
        st.subheader("Visualisasi 3D Tank")
        col1, col2 = st.columns(2)
        with col1:
            fig_3d = PlotlyVisualization.plot_tank_3d(simulator)
            st.plotly_chart(fig_3d, use_container_width=True)
        with col2:
            st.subheader("Informasi Tank")
            st.write(f"**Radius:** {config.tank_radius} m")
            st.write(f"**Tinggi:** {config.tank_height} m")
            st.write(f"**Kapasitas:** {config.tank_volume:.2f} m³")
            st.write(f"**Level Saat Ini:** {results['final_water_level']:.2f} m")
            st.write(f"**Persentase:** {results['fill_percentage']:.1f}%")
    
    with tab2:
        st.subheader("Laju Aliran Air Masuk dan Keluar")
        fig_flow = PlotlyVisualization.plot_flow_rates(simulator)
        st.plotly_chart(fig_flow, use_container_width=True)
        
        # Estimasi waktu
        st.subheader("Estimasi Waktu")
        col1, col2, col3 = st.columns(3)
        with col1:
            fill_time = config.tank_area * (config.target_water_level - config.initial_water_level) / config.inlet_flow_rate if config.inlet_flow_rate > 0 else 0
            st.metric("Estimasi Waktu Pengisian", f"{fill_time:.1f} menit")
        with col2:
            drain_time = config.tank_area * config.initial_water_level / config.outlet_flow_rate if config.outlet_flow_rate > 0 else 0
            st.metric("Estimasi Waktu Pengosongan", f"{drain_time:.1f} menit")
        with col3:
            st.metric("Waktu Simulasi", f"{config.simulation_time} menit")
    
    with tab3:
        st.subheader("Profil Volume Air dalam Tank")
        fig_vol = PlotlyVisualization.plot_volume_profile(simulator)
        st.plotly_chart(fig_vol, use_container_width=True)
        
        # Evaluasi kinerja
        st.subheader("Evaluasi Kinerja Sistem")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if results['fill_percentage'] >= 90:
                st.success("✅ Tank hampir penuh")
            elif results['fill_percentage'] >= 50:
                st.warning("⚠️ Tank setengah terisi")
            else:
                st.error("❌ Tank masih kosong")
        
        with col2:
            if results['time_to_target']:
                st.success(f"✅ Target tercapai dalam {results['time_to_target']:.1f} menit")
            else:
                st.warning("⚠️ Target belum tercapai")
        
        with col3:
            if results['system_efficiency'] >= 80:
                st.success("✅ Efisiensi tinggi")
            elif results['system_efficiency'] >= 50:
                st.warning("⚠️ Efisiensi sedang")
            else:
                st.error("❌ Efisiensi rendah")
    
    with tab4:
        st.subheader("Analisis Sensitivitas Parameter")
        
        # Pilih parameter untuk analisis sensitivitas
        param_options = {
            "Flow Rate Masuk": "inlet_flow_rate",
            "Flow Rate Keluar": "outlet_flow_rate",
            "Radius Tank": "tank_radius",
            "Tinggi Tank": "tank_height"
        }
        
        selected_param = st.selectbox(
            "Pilih parameter untuk analisis sensitivitas:",
            list(param_options.keys())
        )
        
        param_name = param_options[selected_param]
        
        if param_name == "inlet_flow_rate":
            values = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        elif param_name == "outlet_flow_rate":
            values = [0.1, 0.2, 0.3, 0.4, 0.5]
        elif param_name == "tank_radius":
            values = [1.0, 1.5, 2.0, 2.5, 3.0]
        else:  # tank_height
            values = [3.0, 4.0, 5.0, 6.0, 7.0]
        
        if st.button("Jalankan Analisis Sensitivitas", type="primary"):
            with st.spinner(f"Menjalankan analisis untuk {selected_param}..."):
                analysis = SensitivityAnalysis.analyze_parameter_sensitivity(
                    config, param_name, values, is_filling, is_draining
                )
                
                # Buat dataframe hasil
                analysis_data = []
                for result in analysis['results']:
                    analysis_data.append({
                        'Nilai': result['value'],
                        'Waktu ke Target (menit)': result['metrics']['time_to_target'] or 0,
                        'Level Akhir (m)': result['metrics']['final_water_level'],
                        'Persentase Terisi (%)': result['metrics']['fill_percentage'],
                        'Efisiensi (%)': result['metrics']['system_efficiency']
                    })
                
                df_analysis = pd.DataFrame(analysis_data)
                
                # Tampilkan tabel
                st.dataframe(df_analysis.style.format({
                    'Waktu ke Target (menit)': '{:.1f}',
                    'Level Akhir (m)': '{:.2f}',
                    'Persentase Terisi (%)': '{:.1f}',
                    'Efisiensi (%)': '{:.1f}'
                }), use_container_width=True)
                
                # Buat grafik sensitivitas
                fig_sens = go.Figure()
                
                for metric, color in [('Level Akhir (m)', 'blue'), 
                                     ('Persentase Terisi (%)', 'green'),
                                     ('Efisiensi (%)', 'red')]:
                    fig_sens.add_trace(go.Scatter(
                        x=df_analysis['Nilai'],
                        y=df_analysis[metric],
                        mode='lines+markers',
                        name=metric,
                        line=dict(color=color, width=2),
                        hovertemplate=f'{selected_param}: %{{x}} <br>{metric}: %{{y:.1f}}<extra></extra>'
                    ))
                
                fig_sens.update_layout(
                    title=f"Sensitivitas {selected_param}",
                    xaxis_title=selected_param,
                    yaxis_title="Nilai Metrik",
                    hovermode="x unified",
                    template="plotly_white",
                    height=500
                )
                
                st.plotly_chart(fig_sens, use_container_width=True)
                
                # Simulasi perbandingan
                st.subheader("Simulasi Perbandingan Skenario")
                
                scenarios = []
                labels = []
                
                for i, result in enumerate(analysis['results']):
                    scenarios.append(result['simulator'])
                    labels.append(f"{selected_param} = {result['value']}")
                
                if len(scenarios) > 1:
                    fig_comp = PlotlyVisualization.plot_comparison_chart(scenarios, labels)
                    st.plotly_chart(fig_comp, use_container_width=True)
    
    with tab5:
        st.subheader("Data Simulasi")
        
        # Buat dataframe dari hasil
        data = {
            'Waktu (menit)': simulator.time_history,
            'Level Air (m)': simulator.water_level_history,
            'Volume (m³)': simulator.volume_history,
            'Flow In (m³/menit)': simulator.flow_in_history,
            'Flow Out (m³/menit)': simulator.flow_out_history
        }
        
        df = pd.DataFrame(data)
        
        # Tampilkan tabel
        st.dataframe(df.style.format({
            'Waktu (menit)': '{:.1f}',
            'Level Air (m)': '{:.2f}',
            'Volume (m³)': '{:.2f}',
            'Flow In (m³/menit)': '{:.3f}',
            'Flow Out (m³/menit)': '{:.3f}'
        }), use_container_width=True, height=400)
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Data sebagai CSV",
            data=csv,
            file_name="hasil_simulasi_water_tank.csv",
            mime="text/csv"
        )
        
        # Tampilkan parameter simulasi
        with st.expander("📋 Parameter Simulasi Lengkap"):
            param_dict = {
                "Radius Tank": f"{config.tank_radius} m",
                "Tinggi Tank": f"{config.tank_height} m",
                "Kapasitas Tank": f"{config.tank_volume:.2f} m³",
                "Level Air Awal": f"{config.initial_water_level} m",
                "Level Air Target": f"{config.target_water_level} m",
                "Flow Rate Masuk": f"{config.inlet_flow_rate} m³/menit",
                "Flow Rate Keluar": f"{config.outlet_flow_rate} m³/menit",
                "Mode Operasi": operation_mode,
                "Waktu Simulasi": f"{config.simulation_time} menit"
            }
            
            for param, value in param_dict.items():
                st.write(f"**{param}:** {value}")
    
    # Footer
    st.markdown("---")
    st.markdown("**Modul Praktikum 4: Continuous Simulation - Pemodelan dan Simulasi (MODSIM)**")


if __name__ == "__main__":
    main()