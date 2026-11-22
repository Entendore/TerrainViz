import sys
import numpy as np
import os
from scipy.ndimage import map_coordinates, gaussian_filter, uniform_filter, laplace
from scipy.fft import fft2, ifft2, fftfreq
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                               QHBoxLayout, QPushButton, QSlider, QLabel, QGroupBox, 
                               QStatusBar, QFileDialog, QCheckBox, QComboBox, QDialog, 
                               QTabWidget, QScrollArea)
from PySide6.QtCore import Qt, QTimer, QElapsedTimer, QPoint, QRectF
from PySide6.QtGui import QImage, QPainter, QMouseEvent, QPen, QColor

class HistogramWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(120)
        self.data = None
        
    def set_data(self, arr):
        hist, _ = np.histogram(arr, bins=32, range=(0, 1))
        self.data = hist
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w = self.width(); h = self.height()
        painter.fillRect(self.rect(), QColor(40, 40, 40))
        if self.data is None: return
        max_val = np.max(self.data)
        if max_val == 0: return
        bar_width = w / len(self.data)
        painter.setPen(QPen(QColor(0, 122, 204), 1))
        painter.setBrush(QColor(0, 122, 204, 150))
        for i, val in enumerate(self.data):
            bar_h = (val / max_val) * (h - 10)
            painter.drawRect(int(i * bar_width), int(h - bar_h), int(bar_width - 1), int(bar_h))

class ProfileDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Terrain Cross-Section Profile")
        self.setModal(False)
        self.setMinimumSize(600, 300)
        self.terrain_profile = None; self.water_profile = None
        self.snow_profile = None; self.ground_profile = None
        
    def set_data(self, terrain, water, snow, ground):
        self.terrain_profile = terrain; self.water_profile = water
        self.snow_profile = snow; self.ground_profile = ground
        self.update()

    def paintEvent(self, event):
        if self.terrain_profile is None: return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        w = self.width(); h = self.height()
        painter.fillRect(self.rect(), QColor(30, 30, 30))
        
        n = len(self.terrain_profile)
        max_t = np.max(self.terrain_profile + self.water_profile + self.snow_profile) + 0.1
        min_t = np.min(self.terrain_profile) - 0.1
        range_t = max_t - min_t
        
        def map_y(val): return h - ((val - min_t) / range_t) * (h - 40) - 20

        painter.setBrush(QColor(100, 80, 50, 150))
        poly_g = [QPoint(0, h)]
        for i, g_val in enumerate(self.ground_profile):
            poly_g.append(QPoint(int((i / (n - 1)) * w), int(map_y(g_val))))
        poly_g.append(QPoint(w, h))
        painter.drawPolygon(poly_g)

        painter.setPen(QPen(QColor(150, 100, 50), 2))
        path_terrain = [QPoint(int((i / (n - 1)) * w), int(map_y(t))) for i, t in enumerate(self.terrain_profile)]
        painter.drawPolyline(path_terrain)
        painter.setBrush(QColor(80, 50, 20, 200))
        painter.drawPolygon(path_terrain + [QPoint(w, h), QPoint(0, h)])

        painter.setPen(QPen(QColor(50, 130, 220), 2))
        path_water = [QPoint(int((i / (n - 1)) * w), int(map_y(self.terrain_profile[i] + w_val))) for i, w_val in enumerate(self.water_profile)]
        painter.drawPolyline(path_water)
        
        painter.setPen(QPen(QColor(240, 240, 255), 2))
        path_snow = [QPoint(int((i / (n - 1)) * w), int(map_y(self.terrain_profile[i] + self.water_profile[i] + s_val))) for i, s_val in enumerate(self.snow_profile)]
        painter.drawPolyline(path_snow)

class ErosionSimulation:
    def __init__(self, width=256, height=256, preset="Mountains"):
        self.width = width; self.height = height; self.preset = preset
        self.terrain = self._generate_terrain(preset)
        
        self.bedrock = self.terrain - 0.05
        self.sediment_thickness = np.full_like(self.terrain, 0.05)
        
        self.water = np.zeros_like(self.terrain)
        self.sediment = np.zeros_like(self.terrain)
        self.vegetation = np.zeros_like(self.terrain)
        self.snow = np.zeros_like(self.terrain)
        self.groundwater = np.zeros_like(self.terrain)
        self.moisture = np.zeros_like(self.terrain)
        
        np.random.seed(np.random.randint(1, 10000))
        
        self.dip_angle = 20.0
        self.dip_dir = 90.0
        self._update_3d_hardness()
        
        uplift_noise = np.random.randn(self.height, self.width)
        self.uplift_map = gaussian_filter(uplift_noise, sigma=30)
        self.uplift_map = (self.uplift_map - self.uplift_map.min()) / (self.uplift_map.max() - self.uplift_map.min())
        
        self.vel_x = np.zeros_like(self.terrain); self.vel_y = np.zeros_like(self.terrain)
        
        self.storm_center = np.array([width/2, height/2])
        self.storm_vel = np.random.randn(2)
        self.storm_radius = 30

    def _update_3d_hardness(self):
        dip_rad = np.radians(self.dip_angle)
        dir_rad = np.radians(self.dip_dir)
        x = np.linspace(0, 10, self.width); y = np.linspace(0, 10, self.height)
        X, Y = np.meshgrid(x, y)
        Z = self.terrain - 0.5
        strata_coord = (X * np.cos(dir_rad) * np.sin(dip_rad) + 
                        Y * np.sin(dir_rad) * np.sin(dip_rad) - 
                        Z * np.cos(dip_rad))
        noise = np.random.randn(self.height, self.width) * 0.5
        layers = np.sin(strata_coord * 3.0) + noise
        self.hardness = (layers - layers.min()) / (layers.max() - layers.min())
        self.hardness = 0.2 + self.hardness * 0.8

    def _generate_terrain(self, preset):
        np.random.seed(np.random.randint(1, 10000))
        x = np.linspace(0, 10, self.width); y = np.linspace(0, 10, self.height)
        X, Y = np.meshgrid(x, y)
        noise = np.random.randn(self.height, self.width)
        f = np.fft.fft2(noise); fx = np.fft.fftfreq(self.width, d=0.1); fy = np.fft.fftfreq(self.height, d=0.1)
        FX, FY = np.meshgrid(fx, fy)
        terrain = np.real(np.fft.ifft2(f * (1.0 / (np.sqrt(FX**2 + FY**2) + 1e-5))))
        terrain = (terrain - terrain.min()) / (terrain.max() - terrain.min())
        
        if preset == "Mountains":
            terrain += np.exp(-((X-3)**2 + (Y-3)**2) * 0.2) * 0.8
            terrain += np.exp(-((X-7)**2 + (Y-8)**2) * 0.3) * 0.5
        elif preset == "Canyon":
            terrain = np.ones_like(terrain) * 0.8
            terrain -= np.exp(-((Y-5)**2) * 0.1) * 0.7
        elif preset == "Coastline":
            terrain -= X * 0.05; terrain = np.clip(terrain, 0, 1)
        elif preset == "Volcano":
            terrain = np.ones_like(terrain) * 0.2
            terrain += np.exp(-((X-5)**2 + (Y-5)**2) * 0.1) * 1.2
            terrain -= np.exp(-((X-5)**2 + (Y-5)**2) * 1.5) * 0.4
        elif preset == "Archipelago":
            terrain -= 0.4
            for _ in range(5):
                cx, cy = np.random.uniform(2, 8, 2)
                terrain += np.exp(-((X-cx)**2 + (Y-cy)**2) * np.random.uniform(0.5, 1.5)) * np.random.uniform(0.4, 0.8)
        return terrain

    def load_heightmap(self, arr):
        self.terrain = arr
        self.bedrock = arr - 0.05
        self.sediment_thickness = np.full_like(arr, 0.05)
        self.water = np.zeros_like(arr); self.sediment = np.zeros_like(arr)
        self.vegetation = np.zeros_like(arr); self.snow = np.zeros_like(arr)
        self.groundwater = np.zeros_like(arr); self.moisture = np.zeros_like(arr)

    def add_water(self, x, y, radius, amount):
        y_grid, x_grid = np.ogrid[-y:self.height-y, -x:self.width-x]
        mask = x_grid*x_grid + y_grid*y_grid <= radius*radius
        self.water[mask] += amount

    def add_terrain(self, x, y, radius, amount):
        y_grid, x_grid = np.ogrid[-y:self.height-y, -x:self.width-x]
        mask = x_grid*x_grid + y_grid*y_grid <= radius*radius
        falloff = np.exp(-(x_grid*x_grid + y_grid*y_grid) / (radius/2.0)**2)
        self.sediment_thickness[mask] += amount * falloff[mask]
        self.terrain[mask] += amount * falloff[mask]

    def apply_fault(self, throw_magnitude):
        cx, cy = self.width//2, self.height//2
        angle = np.random.uniform(0, 360)
        x = np.linspace(0, 10, self.width); y = np.linspace(0, 10, self.height)
        X, Y = np.meshgrid(x, y)
        val = np.sin(np.radians(angle)) * (X - x[cx]) - np.cos(np.radians(angle)) * (Y - y[cy])
        hanging_wall = val > 0
        foot_wall = val < 0
        fault_dist = np.abs(val)
        smooth_mask = np.exp(-fault_dist**2 * 5)
        offset = throw_magnitude * smooth_mask
        self.bedrock[hanging_wall] -= offset[hanging_wall]
        self.bedrock[foot_wall] += offset[foot_wall]
        self.terrain = self.bedrock + self.sediment_thickness
        self._update_3d_hardness()

    def smooth_terrain(self, x, y, radius):
        mask = np.zeros_like(self.terrain)
        y_grid, x_grid = np.ogrid[-y:self.height-y, -x:self.width-x]
        mask[x_grid*x_grid + y_grid*y_grid <= radius*radius] = 1.0
        blurred = gaussian_filter(self.terrain, sigma=2)
        self.terrain = self.terrain * (1 - mask) + blurred * mask

    def set_sea_level(self, level):
        actual_level = self.terrain.min() + (self.terrain.max() - self.terrain.min()) * level
        self.water += np.maximum(0, actual_level - (self.terrain + self.water))

    def apply_thermal_erosion(self, talus=0.05, iterations=2, target='terrain'):
        arr = self.terrain if target == 'terrain' else self.snow
        eff_talus = talus if target == 'snow' else talus - (self.moisture * 0.04)
        for _ in range(iterations):
            h = arr
            dh_l = np.empty_like(h); dh_l[:, :-1] = h[:, 1:] - h[:, :-1]; dh_l[:, -1] = 0
            dh_r = np.empty_like(h); dh_r[:, 1:] = h[:, :-1] - h[:, 1:]; dh_r[:, 0] = 0
            dh_t = np.empty_like(h); dh_t[:-1, :] = h[1:, :] - h[:-1, :]; dh_t[-1, :] = 0
            dh_b = np.empty_like(h); dh_b[1:, :] = h[:-1, :] - h[1:, :]; dh_b[0, :] = 0
            e_l = np.maximum(dh_l - eff_talus, 0) * 0.5
            e_r = np.maximum(dh_r - eff_talus, 0) * 0.5
            e_t = np.maximum(dh_t - eff_talus, 0) * 0.5
            e_b = np.maximum(dh_b - eff_talus, 0) * 0.5
            arr -= (e_l + e_r + e_t + e_b)
            dep = np.zeros_like(arr)
            dep[:, :-1] += e_l[:, 1:]; dep[:, 1:] += e_r[:, :-1]
            dep[:-1, :] += e_t[1:, :]; dep[1:, :] += e_b[:-1, :]
            arr += dep

    def advect_sediment(self):
        h, w = self.sediment.shape
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        x_back = np.clip(x - self.vel_x, 0, w - 1.001)
        y_back = np.clip(y - self.vel_y, 0, h - 1.001)
        self.sediment = map_coordinates(self.sediment, np.array([y_back.flatten(), x_back.flatten()]), mode='nearest', order=1).reshape(h, w)

    def apply_wind_erosion(self, wind_strength, wind_dir):
        if wind_strength == 0: return
        dx = int(round(np.cos(np.radians(wind_dir)) * 2))
        dy = int(round(np.sin(np.radians(wind_dir)) * 2))
        if dx == 0 and dy == 0: return
        t_downwind = np.roll(self.terrain, (-dy, -dx), axis=(0, 1))
        diff = t_downwind - self.terrain
        erode = np.maximum(-diff, 0) * wind_strength * 0.001 * (1.0 - self.hardness) * (1.0 - self.vegetation)
        self.terrain -= erode
        self.terrain += np.roll(erode, (dy, dx), axis=(0, 1))

    def update_vegetation(self):
        dzdx, dzdy = np.gradient(self.terrain)
        slope = np.sqrt(dzdx**2 + dzdy**2)
        grow_mask = (self.groundwater > 0.01) & (slope < 0.15) & (self.water < 0.05) & (self.snow < 0.01)
        self.vegetation[grow_mask] += 0.01
        self.vegetation[~grow_mask] -= 0.05
        self.vegetation = np.clip(self.vegetation, 0, 1)

    def apply_isostasy(self, te_slider_val):
        mass_change = np.mean(self.terrain - self.terrain_old)
        if abs(mass_change) > 1e-5:
            Te = te_slider_val / 10.0
            D = (Te**3) * 1e-3
            load = self.terrain - self.terrain_old
            fx = fftfreq(self.width, d=1.0); fy = fftfreq(self.height, d=1.0)
            FX, FY = np.meshgrid(fx, fy)
            k2 = (2*np.pi*FX)**2 + (2*np.pi*FY)**2
            H = 1.0 / (0.1 + D * (k2**2))
            deflection = np.real(ifft2(fft2(load) * H))
            self.terrain += deflection * 0.1
            self.bedrock += deflection * 0.1
        self.terrain_old = self.terrain.copy()

    def step(self, rain_rate=0.001, erosion_rate=0.4, deposition_rate=0.2, 
             evaporation_rate=0.05, thermal_active=True, advect_active=True, veg_active=True,
             uplift_rate=0.0, snow_active=True, infilt_rate=0.01, wind_strength=0.0, wind_dir=0,
             creep_active=True, creep_rate=0.01, shear_threshold=0.001, isostasy_active=False, te_val=10,
             lateral_ero_rate=0.0, stochastic_rain=False):
        
        self.terrain_old = self.terrain.copy()
        
        if uplift_rate > 0: 
            self.terrain += self.uplift_map * uplift_rate
            self.bedrock += self.uplift_map * uplift_rate
            
        if stochastic_rain and rain_rate > 0:
            self.storm_center += self.storm_vel * 2.0
            if self.storm_center[0] < 0 or self.storm_center[0] >= self.width: self.storm_vel[0] *= -1
            if self.storm_center[1] < 0 or self.storm_center[1] >= self.height: self.storm_vel[1] *= -1
            y, x = np.mgrid[0:self.height, 0:self.width]
            dist_sq = (x - self.storm_center[0])**2 + (y - self.storm_center[1])**2
            storm_mask = np.exp(-dist_sq / (2 * self.storm_radius**2))
            self.water += rain_rate * storm_mask * 10.0
        elif rain_rate > 0:
            self.water += rain_rate
            
        if wind_strength > 0: self.apply_wind_erosion(wind_strength, wind_dir)
        
        self.moisture += rain_rate + np.maximum(0, self.water - 0.01) * 0.1
        self.moisture *= 0.98
        
        infilt_amount = np.minimum(self.water, infilt_rate * (1.0 - self.hardness))
        self.water -= infilt_amount; self.groundwater += infilt_amount
        self.groundwater -= np.minimum(self.groundwater, 0.001) 
        baseflow = np.maximum(0, self.groundwater - 0.2) * 0.05 
        self.water += baseflow; self.groundwater -= baseflow
        
        max_v = 0.0
        sub_steps = 1
        total_height = self.terrain + self.water
        
        h_l = np.empty_like(total_height); h_l[:, :-1] = total_height[:, 1:]; h_l[:, -1] = total_height[:, -1]
        h_r = np.empty_like(total_height); h_r[:, 1:] = total_height[:, :-1]; h_r[:, 0] = total_height[:, 0]
        f_r = np.maximum(0, total_height - h_r) * 0.25
        f_l_in = np.empty_like(f_r); f_l_in[:, 1:] = f_r[:, :-1]; f_l_in[:, 0] = 0
        est_vel_x = (f_r - f_l_in) / np.maximum((self.water + h_r - self.terrain)/2, 1e-5)
        max_v = np.max(np.abs(est_vel_x))
        if max_v > 0.2: sub_steps = int(np.ceil(max_v / 0.2))
        sub_steps = np.clip(sub_steps, 1, 5)
        dt = 1.0 / sub_steps
        
        for _ in range(sub_steps):
            total_height = self.terrain + self.water
            h_l = np.empty_like(total_height); h_l[:, :-1] = total_height[:, 1:]; h_l[:, -1] = total_height[:, -1]
            h_r = np.empty_like(total_height); h_r[:, 1:] = total_height[:, :-1]; h_r[:, 0] = total_height[:, 0]
            h_t = np.empty_like(total_height); h_t[:-1, :] = total_height[1:, :]; h_t[-1, :] = total_height[-1, :]
            h_b = np.empty_like(total_height); h_b[1:, :] = total_height[:-1, :]; h_b[0, :] = total_height[0, :]
            
            f_l = np.maximum(0, total_height - h_l) * 0.25 * dt
            f_r = np.maximum(0, total_height - h_r) * 0.25 * dt
            f_t = np.maximum(0, total_height - h_t) * 0.25 * dt
            f_b = np.maximum(0, total_height - h_b) * 0.25 * dt
            
            f_l_in = np.empty_like(f_l); f_l_in[:, :-1] = f_r[:, 1:]; f_l_in[:, -1] = 0
            f_r_in = np.empty_like(f_r); f_r_in[:, 1:] = f_l[:, :-1]; f_r_in[:, 0] = 0
            f_t_in = np.empty_like(f_t); f_t_in[:-1, :] = f_b[1:, :]; f_t_in[-1, :] = 0
            f_b_in = np.empty_like(f_b); f_b_in[1:, :] = f_t[:-1, :]; f_b_in[0, :] = 0
            
            self.water += (f_l_in + f_r_in + f_t_in + f_b_in) - (f_l + f_r + f_t + f_b)
            self.water = np.maximum(self.water, 0)
            
            avg_water_l = (self.water + h_l - self.terrain) / 2
            avg_water_r = (self.water + h_r - self.terrain) / 2
            avg_water_t = (self.water + h_t - self.terrain) / 2
            avg_water_b = (self.water + h_b - self.terrain) / 2
            
            eps = 1e-5
            self.vel_x = (f_r_in - f_r) / np.maximum(avg_water_r, eps) - (f_l - f_l_in) / np.maximum(avg_water_l, eps)
            self.vel_y = (f_b_in - f_b) / np.maximum(avg_water_b, eps) - (f_t - f_t_in) / np.maximum(avg_water_t, eps)
        
        self.vel_x = uniform_filter(self.vel_x, size=3)
        self.vel_y = uniform_filter(self.vel_y, size=3)
        
        vel_mag = np.sqrt(self.vel_x**2 + self.vel_y**2)
        discharge = np.maximum(self.water, 0.01) * vel_mag
        
        dzdx, dzdy = np.gradient(self.terrain)
        slope = np.sqrt(dzdx**2 + dzdy**2)
        
        bedrock_ero_rate = erosion_rate * 0.1 * (discharge**0.5) * slope
        capacity = erosion_rate * (discharge**0.5) * slope
        diff = capacity - self.sediment
        
        eff_hardness = np.clip(self.hardness + self.vegetation * 0.5, 0, 1.5)
        shear_stress = vel_mag * np.maximum(self.water, 0.01)
        erode_mask = shear_stress > shear_threshold
        
        sed_erode = np.where(erode_mask, np.maximum(diff, 0) * deposition_rate * (1.0 - eff_hardness), 0)
        bed_erode = np.where(erode_mask, bedrock_ero_rate * (1.0 - eff_hardness), 0)
        
        actual_sed_erode = np.minimum(sed_erode, self.sediment_thickness)
        actual_bed_erode = np.maximum(0, bed_erode - (sed_erode - actual_sed_erode))
        
        self.sediment_thickness -= actual_sed_erode
        self.bedrock -= actual_bed_erode
        self.sediment += actual_sed_erode + actual_bed_erode
        
        if lateral_ero_rate > 0:
            water_surf = self.terrain + self.water
            lap_w = laplace(water_surf)
            lateral_erode = np.maximum(-lap_w, 0) * self.water * lateral_ero_rate
            self.terrain -= lateral_erode
            self.bedrock -= lateral_erode * (1.0 - self.sediment_thickness)
        
        deposit = np.maximum(-diff, 0) * deposition_rate
        actual_deposit = np.minimum(deposit, self.sediment)
        self.sediment -= actual_deposit
        self.sediment_thickness += actual_deposit
        
        self.terrain = self.bedrock + self.sediment_thickness
        
        if advect_active: self.advect_sediment()
        
        if creep_active:
            Sc = 1.0
            slope_clip = np.minimum(slope, Sc * 0.99)
            q_x = (creep_rate * dzdx) / (1 - (slope_clip/Sc)**2)
            q_y = (creep_rate * dzdy) / (1 - (slope_clip/Sc)**2)
            div_q = np.gradient(q_x, axis=1) + np.gradient(q_y, axis=0)
            self.terrain -= div_q
            self.bedrock = np.minimum(self.bedrock, self.terrain)
            self.sediment_thickness = np.maximum(0, self.terrain - self.bedrock)
            
        if thermal_active: self.apply_thermal_erosion(talus=0.05, iterations=1)
        
        if snow_active:
            t_norm = (self.terrain - self.terrain.min()) / (self.terrain.max() - self.terrain.min() + 1e-5)
            snow_zone = t_norm > 0.65
            self.snow[snow_zone] += rain_rate
            self.water[snow_zone] -= rain_rate 
            self.water = np.maximum(self.water, 0)
            melt_amount = np.minimum(self.snow[~snow_zone], 0.002)
            self.snow[~snow_zone] -= melt_amount; self.water[~snow_zone] += melt_amount
            self.apply_thermal_erosion(talus=0.01, iterations=1, target='snow')
            
        if veg_active: self.update_vegetation()
        if isostasy_active: self.apply_isostasy(te_val)
            
        self.water *= (1.0 - evaporation_rate)

class ErosionCanvas(QWidget):
    def __init__(self, sim):
        super().__init__()
        self.sim = sim
        self.setMouseTracking(True)
        self.mouse_pos = None; self.hover_pos = None
        self.brush_radius = 30
        self.show_contours = True; self.show_flow = False
        self.show_particles = True; self.show_shadows = True; self.show_haze = True
        self.view_mode = "Shaded Relief"; self.palette_mode = "Verdant"
        self.brush_mode = "Raise Terrain"; self.tool_mode = "Brush"
        self.sun_angle = 45.0
        
        self.zoom = 1.0; self.pan_x = 0.0; self.pan_y = 0.0
        self.dragging = False; self.last_drag_pos = None
        
        self.particles = np.zeros((2000, 2), dtype=np.float32)
        self.particles[:, 0] = np.random.uniform(0, sim.width, 2000)
        self.particles[:, 1] = np.random.uniform(0, sim.height, 2000)
        self.profile_start = None; self.profile_end = None
        
        self.detail_noise = np.random.randn(sim.height, sim.width, 2) * 0.3

    def update_particles(self):
        if not self.show_particles: return
        h, w = self.sim.height, self.sim.width
        self.particles[:, 0] = np.clip(self.particles[:, 0], 0, w - 1.001)
        self.particles[:, 1] = np.clip(self.particles[:, 1], 0, h - 1.001)
        coords = self.particles.T[::-1]
        vx = map_coordinates(self.sim.vel_x, coords, order=1, mode='nearest')
        vy = map_coordinates(self.sim.vel_y, coords, order=1, mode='nearest')
        w_val = map_coordinates(self.sim.water, coords, order=1, mode='nearest')
        
        self.particles[:, 0] += vx * 3.0; self.particles[:, 1] += vy * 3.0
        dead_mask = (w_val < 0.01) | (self.particles[:, 0] <= 0) | (self.particles[:, 0] >= w-1) | \
                    (self.particles[:, 1] <= 0) | (self.particles[:, 1] >= h-1)
        num_dead = np.sum(dead_mask)
        if num_dead > 0:
            water_idx = np.argwhere(self.sim.water > 0.05)
            if len(water_idx) > 0:
                self.particles[dead_mask] = water_idx[np.random.choice(len(water_idx), num_dead)].astype(np.float32)

    def compute_shadows(self, t):
        h, w = t.shape
        rad = np.radians(self.sun_angle)
        dx = -np.cos(rad); dy = -np.sin(rad)
        shadow = np.ones_like(t, dtype=np.float32)
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        
        for d in range(1, 40):
            xs = x + dx * d; ys = y + dy * d
            valid = (xs >= 0) & (xs < w-1) & (ys >= 0) & (ys < h-1)
            t_sample = map_coordinates(t, [ys[valid], xs[valid]], order=1, mode='nearest')
            shadow_mask = t[valid] < t_sample - d * 0.03
            shadow[valid] = np.where(shadow_mask, np.minimum(shadow[valid], 0.3), shadow[valid])
        return gaussian_filter(shadow, sigma=1.5)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(15, 15, 15))
        
        painter.translate(self.pan_x, self.pan_y)
        painter.scale(self.zoom, self.zoom)
        
        t = self.sim.terrain; w = self.sim.water; s = self.sim.sediment
        v = self.sim.vegetation; sn = self.sim.snow; m = self.sim.moisture
        st = self.sim.sediment_thickness; hard = self.sim.hardness
        
        t_norm = (t - t.min()) / (t.max() - t.min() + 1e-5)
        w_norm = np.clip(w * 20, 0, 1)
        s_norm = np.clip(s * 10, 0, 1)
        v_norm = np.clip(v, 0, 1)
        sn_norm = np.clip(sn * 5, 0, 1)
        m_norm = np.clip(m * 5, 0, 1)
        st_norm = np.clip(st * 10, 0, 1)
        
        h, width = t.shape
        rgb = np.zeros((h, width, 3), dtype=np.float32)
        dzdx, dzdy = np.gradient(t)
        dzdx += self.detail_noise[:,:,0] * 0.05
        dzdy += self.detail_noise[:,:,1] * 0.05
        
        if self.view_mode == "Heightmap":
            val = (t_norm * 255).astype(np.float32)
            rgb[..., 0] = val; rgb[..., 1] = val; rgb[..., 2] = val
        elif self.view_mode == "Slope Map":
            slope = np.sqrt(dzdx**2 + dzdy**2); slope_norm = np.clip(slope * 15, 0, 1)
            val = ((1.0 - slope_norm) * 255).astype(np.float32)
            rgb[..., 0] = val; rgb[..., 1] = val; rgb[..., 2] = val
        elif self.view_mode == "Vegetation":
            val = (v_norm * 255).astype(np.float32)
            rgb[..., 0] = val * 0.5; rgb[..., 1] = val; rgb[..., 2] = val * 0.2
        elif self.view_mode == "Alluvium Thickness":
            val = (st_norm * 255).astype(np.float32)
            rgb[..., 0] = val; rgb[..., 1] = val * 0.8; rgb[..., 2] = val * 0.4
        elif self.view_mode == "Bedrock Geology":
            rgb[..., 0] = np.interp(hard, [0, 0.5, 1.0], [60, 200, 240])
            rgb[..., 1] = np.interp(hard, [0, 0.5, 1.0], [60, 180, 230])
            rgb[..., 2] = np.interp(hard, [0, 0.5, 1.0], [60, 100, 190])
            norm = np.sqrt(dzdx**2 + dzdy**2 + 1.0); nz = 1.0 / norm
            rad = np.radians(self.sun_angle)
            light_x = np.cos(rad) * -0.7; light_y = np.sin(rad) * -0.7; light_z = 0.8
            light_mag = np.sqrt(light_x**2 + light_y**2 + light_z**2)
            light_x, light_y, light_z = light_x/light_mag, light_y/light_mag, light_z/light_mag
            shade = np.clip((-dzdx * light_x + -dzdy * light_y + nz * light_z), 0.4, 1.0)
            rgb[..., 0] *= shade; rgb[..., 1] *= shade; rgb[..., 2] *= shade
        elif self.view_mode == "Multi-Layer":
            norm = np.sqrt(dzdx**2 + dzdy**2 + 1.0); nz = 1.0 / norm
            rad = np.radians(self.sun_angle)
            light_x = np.cos(rad) * -0.7; light_y = np.sin(rad) * -0.7; light_z = 0.8
            light_mag = np.sqrt(light_x**2 + light_y**2 + light_z**2)
            light_x, light_y, light_z = light_x/light_mag, light_y/light_mag, light_z/light_mag
            shade = np.clip((-dzdx * light_x + -dzdy * light_y + nz * light_z), 0.2, 1.0)
            rgb[..., 0] = np.interp(t_norm, [0, 1], [50, 200])
            rgb[..., 1] = np.interp(t_norm, [0, 1], [50, 200])
            rgb[..., 2] = np.interp(t_norm, [0, 1], [50, 200])
            rgb[..., 0] = rgb[..., 0] * (1 - v_norm) + 40 * v_norm
            rgb[..., 1] = rgb[..., 1] * (1 - v_norm) + 120 * v_norm
            rgb[..., 2] = rgb[..., 2] * (1 - v_norm) + 20 * v_norm
            rgb[..., 2] = rgb[..., 2] * (1 - m_norm) + 150 * m_norm
            rgb[..., 0] *= shade; rgb[..., 1] *= shade; rgb[..., 2] *= shade
        else: # Shaded Relief
            norm = np.sqrt(dzdx**2 + dzdy**2 + 1.0); nz = 1.0 / norm
            rad = np.radians(self.sun_angle)
            light_x = np.cos(rad) * -0.7; light_y = np.sin(rad) * -0.7; light_z = 0.8
            light_mag = np.sqrt(light_x**2 + light_y**2 + light_z**2)
            light_x, light_y, light_z = light_x/light_mag, light_y/light_mag, light_z/light_mag
            shade = np.clip((-dzdx * light_x + -dzdy * light_y + nz * light_z), 0.2, 1.0)
            local_avg = uniform_filter(t, size=5)
            ao = np.clip(1.0 - (local_avg - t) * 10.0, 0.4, 1.0)
            shade *= ao
            
            if self.show_shadows: shade *= self.compute_shadows(t)
            
            if self.palette_mode == "Arid":
                rgb[..., 0] = np.interp(t_norm, [0, 0.4, 0.8, 1.0], [80, 160, 200, 255])
                rgb[..., 1] = np.interp(t_norm, [0, 0.4, 0.8, 1.0], [60, 100, 130, 240])
                rgb[..., 2] = np.interp(t_norm, [0, 0.4, 0.8, 1.0], [20, 40, 60, 220])
            elif self.palette_mode == "Arctic":
                rgb[..., 0] = np.interp(t_norm, [0, 0.4, 0.8, 1.0], [50, 180, 230, 255])
                rgb[..., 1] = np.interp(t_norm, [0, 0.4, 0.8, 1.0], [80, 200, 240, 255])
                rgb[..., 2] = np.interp(t_norm, [0, 0.4, 0.8, 1.0], [120, 220, 255, 255])
            else: # Verdant
                rgb[..., 0] = np.interp(t_norm, [0, 0.4, 0.8, 1.0], [40, 110, 150, 255])
                rgb[..., 1] = np.interp(t_norm, [0, 0.4, 0.8, 1.0], [80, 90, 110, 255])
                rgb[..., 2] = np.interp(t_norm, [0, 0.4, 0.8, 1.0], [20, 40, 80, 255])
                veg_r = np.interp(t_norm, [0, 0.4, 0.8, 1.0], [20, 40, 60, 100])
                veg_g = np.interp(t_norm, [0, 0.4, 0.8, 1.0], [80, 120, 100, 100])
                veg_b = np.interp(t_norm, [0, 0.4, 0.8, 1.0], [10, 20, 30, 40])
                rgb[..., 0] = rgb[..., 0] * (1 - v_norm) + veg_r * v_norm
                rgb[..., 1] = rgb[..., 1] * (1 - v_norm) + veg_g * v_norm
                rgb[..., 2] = rgb[..., 2] * (1 - v_norm) + veg_b * v_norm
            
            wetness = np.clip(m_norm * 0.6, 0, 0.7)
            rgb[..., 0] *= (1.0 - wetness)
            rgb[..., 1] *= (1.0 - wetness)
            rgb[..., 2] *= (1.0 - wetness * 0.5)
            
            rgb[..., 0] *= shade; rgb[..., 1] *= shade; rgb[..., 2] *= shade
            
            if self.show_contours:
                for level in np.linspace(0.1, 0.9, 8):
                    dist = np.abs(t_norm - level)
                    contour_mask = np.clip(1.0 - dist * 200.0, 0, 1) * 0.5
                    rgb[..., 0] = rgb[..., 0] * (1 - contour_mask) + 20 * contour_mask
                    rgb[..., 1] = rgb[..., 1] * (1 - contour_mask) + 20 * contour_mask
                    rgb[..., 2] = rgb[..., 2] * (1 - contour_mask) + 20 * contour_mask
            
            if self.show_haze:
                haze_color = np.array([180, 190, 200], dtype=np.float32)
                haze_amount = np.clip((0.3 - t_norm) * 2.0, 0, 0.6)
                rgb[..., 0] = rgb[..., 0] * (1 - haze_amount[..., None]) + haze_color * haze_amount[..., None]
                rgb[..., 1] = rgb[..., 1] * (1 - haze_amount[..., None]) + haze_color * haze_amount[..., None]
                rgb[..., 2] = rgb[..., 2] * (1 - haze_amount[..., None]) + haze_color * haze_amount[..., None]
        
        water_mask = w_norm > 0.01
        vel_mag = np.sqrt(self.sim.vel_x**2 + self.sim.vel_y**2)
        vel_norm = np.clip(vel_mag * 5, 0, 1)
        
        w_r = np.interp(w_norm, [0, 1], [80, 20]) 
        w_g = np.interp(w_norm, [0, 1], [150, 50]) 
        w_b = np.interp(w_norm, [0, 1], [200, 100]) 
        
        w_r = np.interp(s_norm, [0, 1], w_r, 120)
        w_g = np.interp(s_norm, [0, 1], w_g, 80)
        w_b = np.interp(s_norm, [0, 1], w_b, 40) 
        
        total_h = t + w
        dzdx_w, dzdy_w = np.gradient(total_h)
        spec = np.clip(-(dzdx_w * light_x + dzdy_w * light_y) + 1.0 * light_z, 0, 1)
        spec = np.power(spec, 32) * np.maximum(w_norm, 0) * 255
        
        foam = vel_norm * w_norm * 0.8
        w_r = np.clip(w_r * (1 - foam) + 255 * foam + spec, 0, 255)
        w_g = np.clip(w_g * (1 - foam) + 255 * foam + spec, 0, 255)
        w_b = np.clip(w_b * (1 - foam) + 255 * foam + spec, 0, 255)
        
        alpha = np.clip(w_norm * 2.0, 0, 0.85)
        rgb[..., 0] = np.where(water_mask, rgb[..., 0] * (1 - alpha) + w_r * alpha, rgb[..., 0])
        rgb[..., 1] = np.where(water_mask, rgb[..., 1] * (1 - alpha) + w_g * alpha, rgb[..., 1])
        rgb[..., 2] = np.where(water_mask, rgb[..., 2] * (1 - alpha) + w_b * alpha, rgb[..., 2])
        
        snow_mask = sn_norm > 0.01
        snow_alpha = np.clip(sn_norm * 2.0, 0, 0.95)
        rgb[..., 0] = np.where(snow_mask, rgb[..., 0] * (1 - snow_alpha) + 250 * snow_alpha, rgb[..., 0])
        rgb[..., 1] = np.where(snow_mask, rgb[..., 1] * (1 - snow_alpha) + 250 * snow_alpha, rgb[..., 1])
        rgb[..., 2] = np.where(snow_mask, rgb[..., 2] * (1 - snow_alpha) + 255 * snow_alpha, rgb[..., 2])
        
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        rgb = np.ascontiguousarray(rgb.transpose(1, 0, 2))
        q_img = QImage(rgb.data, width, h, 3 * width, QImage.Format_RGB888)
        
        draw_w = self.width() / self.zoom
        draw_h = self.height() / self.zoom
        painter.drawImage(QRectF(0, 0, draw_w, draw_h), q_img)
        
        if self.show_flow:
            painter.setPen(QPen(QColor(255, 255, 0, 200), 1 / self.zoom))
            step = 16
            for gy in range(step//2, h, step):
                for gx in range(step//2, width, step):
                    if self.sim.water[gy, gx] > 0.01:
                        vx = self.sim.vel_x[gy, gx]; vy = self.sim.vel_y[gy, gx]
                        if np.sqrt(vx**2 + vy**2) > 0.005:
                            scale = 40
                            sx1 = (gx / width) * draw_w; sy1 = (gy / h) * draw_h
                            sx2 = ((gx + vx * scale) / width) * draw_w
                            sy2 = ((gy + vy * scale) / h) * draw_h
                            painter.drawLine(QPoint(int(sx1), int(sy1)), QPoint(int(sx2), int(sy2)))
        
        if self.show_particles:
            painter.setPen(QPen(QColor(255, 255, 255, 180), 1.5 / self.zoom))
            for p in self.particles:
                painter.drawPoint(QPoint(int((p[0] / width) * draw_w), int((p[1] / h) * draw_h)))
        
        if self.profile_start and self.profile_end:
            painter.setPen(QPen(QColor(255, 0, 0, 255), 2 / self.zoom))
            painter.drawLine(self.profile_start, self.profile_end)
        
        if self.mouse_pos and self.tool_mode == "Brush":
            painter.resetTransform()
            painter.setPen(Qt.white)
            painter.drawEllipse(self.mouse_pos, self.brush_radius, self.brush_radius)

    def wheelEvent(self, event):
        factor = 1.15 if event.angleDelta().y() > 0 else 1/1.15
        self.zoom = np.clip(self.zoom * factor, 0.5, 10.0)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent):
        self.mouse_pos = event.position()
        if self.dragging:
            self.pan_x += event.position().x() - self.last_drag_pos.x()
            self.pan_y += event.position().y() - self.last_drag_pos.y()
            self.last_drag_pos = event.position()
            self.update()
            return
            
        self.hover_pos = event.position()
        self.update_inspector()
        if self.tool_mode == "Profile" and event.buttons() == Qt.LeftButton:
            self.profile_end = self.mouse_pos; self.update(); return

        draw_w = self.width() / self.zoom
        draw_h = self.height() / self.zoom
        sx = (event.position().x() - self.pan_x) / self.zoom / draw_w * self.sim.width
        sy = (event.position().y() - self.pan_y) / self.zoom / draw_h * self.sim.height
        gx, gy = int(sx), int(sy)
        r = int(self.brush_radius * (self.sim.width / self.width()))
        
        if event.buttons() == Qt.RightButton: self.sim.add_water(gx, gy, r, 0.2)
        elif event.buttons() == Qt.LeftButton:
            if self.brush_mode == "Raise Terrain": self.sim.add_terrain(gx, gy, r, 0.05)
            elif self.brush_mode == "Lower Terrain": self.sim.add_terrain(gx, gy, r, -0.05)
            elif self.brush_mode == "Smooth Terrain": self.sim.smooth_terrain(gx, gy, r)
            elif self.brush_mode == "Rain": self.sim.add_water(gx, gy, r, 0.2)
            elif self.brush_mode == "Water Bomb": self.sim.add_water(gx, gy, r, 2.0)

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MiddleButton:
            self.dragging = True; self.last_drag_pos = event.position()
        elif self.tool_mode == "Profile" and event.button() == Qt.LeftButton:
            self.profile_start = event.position(); self.profile_end = event.position(); self.update()
        else: self.mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.MiddleButton: self.dragging = False
        elif self.tool_mode == "Profile" and event.button() == Qt.LeftButton: self.calculate_profile()
        else: self.mouse_pos = None; self.update()

    def update_inspector(self):
        if not self.hover_pos: return
        draw_w = self.width() / self.zoom
        draw_h = self.height() / self.zoom
        sx = int((self.hover_pos.x() - self.pan_x) / self.zoom / draw_w * self.sim.width)
        sy = int((self.hover_pos.y() - self.pan_y) / self.zoom / draw_h * self.sim.height)
        sx = np.clip(sx, 0, self.sim.width - 1); sy = np.clip(sy, 0, self.sim.height - 1)
        self.parent().update_inspector_data(sx, sy)

    def calculate_profile(self):
        if not self.profile_start or not self.profile_end: return
        draw_w = self.width() / self.zoom
        draw_h = self.height() / self.zoom
        x1 = int((self.profile_start.x() - self.pan_x) / self.zoom / draw_w * self.sim.width)
        y1 = int((self.profile_start.y() - self.pan_y) / self.zoom / draw_h * self.sim.height)
        x2 = int((self.profile_end.x() - self.pan_x) / self.zoom / draw_w * self.sim.width)
        y2 = int((self.profile_end.y() - self.pan_y) / self.zoom / draw_h * self.sim.height)
        n = int(np.sqrt((x2-x1)**2 + (y2-y1)**2))
        if n < 2: return
        x_c = np.linspace(x1, x2, n); y_c = np.linspace(y1, y2, n)
        self.parent().show_profile_dialog(
            map_coordinates(self.sim.terrain, [y_c, x_c], order=1),
            map_coordinates(self.sim.water, [y_c, x_c], order=1),
            map_coordinates(self.sim.snow, [y_c, x_c], order=1),
            map_coordinates(self.sim.groundwater, [y_c, x_c], order=1)
        )

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Academic Geomorphic Simulator (Tabbed UI)")
        self.resize(1300, 850)
        self.setStyleSheet("""
            QMainWindow { background-color: #1e1e1e; }
            QWidget { color: #d4d4d4; font-family: Segoe UI, Arial; font-size: 12px; }
            QPushButton { background-color: #007acc; border: none; padding: 8px; border-radius: 4px; color: white; font-weight: bold;}
            QPushButton:hover { background-color: #0098ff; }
            QPushButton:pressed { background-color: #005a9e; }
            QPushButton:checked { background-color: #005a9e; }
            QSlider::groove:horizontal { border: 1px solid #3c3c3c; height: 4px; background: #2d2d2d; border-radius: 2px; }
            QSlider::handle:horizontal { background: #007acc; width: 14px; margin: -5px 0; border-radius: 7px; }
            QGroupBox { border: 1px solid #3c3c3c; border-radius: 4px; margin-top: 10px; padding-top: 10px; font-weight: bold; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px; }
            QCheckBox { spacing: 6px; }
            QComboBox { background-color: #2d2d2d; border: 1px solid #3c3c3c; padding: 4px; border-radius: 2px; }
            QTabWidget::pane { border: 1px solid #3c3c3c; border-radius: 4px; }
            QTabBar::tab { background-color: #2d2d2d; padding: 8px 12px; border: 1px solid #3c3c3c; border-bottom: none; border-top-left-radius: 4px; border-top-right-radius: 4px; }
            QTabBar::tab:selected { background-color: #007acc; color: white; }
            QToolTip { background-color: #2d2d2d; color: #d4d4d4; border: 1px solid #007acc; }
            QScrollArea { border: none; }
        """)
        
        self.sim = ErosionSimulation(256, 256, preset="Mountains")
        
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QHBoxLayout(central_widget)
        
        self.canvas = ErosionCanvas(self.sim)
        layout.addWidget(self.canvas, stretch=1)
        
        controls_widget = QWidget()
        controls_widget.setFixedWidth(350)
        controls_layout = QVBoxLayout(controls_widget)
        controls_layout.setSpacing(0)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(controls_widget)
        
        self.profile_dialog = ProfileDialog(self)
        self.tabs = QTabWidget()
        controls_layout.addWidget(self.tabs)
        
        def add_slider(parent_layout, label_text, min_val, max_val, init_val, divisor=1.0, tooltip=""):
            lay = QVBoxLayout()
            lbl = QLabel(f"{label_text}: {init_val/divisor:.2f}")
            slider = QSlider(Qt.Horizontal)
            slider.setRange(min_val, max_val); slider.setValue(init_val)
            slider.setToolTip(tooltip)
            slider.valueChanged.connect(lambda v: lbl.setText(f"{label_text}: {v/divisor:.2f}"))
            lay.addWidget(lbl); lay.addWidget(slider)
            parent_layout.addLayout(lay)
            return slider

        def create_tab(name):
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            content = QWidget()
            layout = QVBoxLayout(content)
            layout.setAlignment(Qt.AlignTop)
            scroll.setWidget(content)
            self.tabs.addTab(scroll, name)
            return layout

        # --- TAB 1: Simulation ---
        tab1_layout = create_tab("Simulation")
        
        sim_group = QGroupBox("Simulation Controls")
        sim_layout = QVBoxLayout(sim_group)
        tab1_layout.addWidget(sim_group)
        
        self.start_btn = QPushButton("▶ Start / Pause Sim")
        self.start_btn.setCheckable(True); self.start_btn.clicked.connect(self.toggle_timer)
        sim_layout.addWidget(self.start_btn)
        
        preset_lbl = QLabel("Terrain Preset:"); sim_layout.addWidget(preset_lbl)
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(["Mountains", "Canyon", "Coastline", "Volcano", "Archipelago"])
        self.preset_combo.currentTextChanged.connect(self.reset_sim)
        sim_layout.addWidget(self.preset_combo)
        
        io_layout = QHBoxLayout()
        self.import_btn = QPushButton("📂 Import H-Map")
        self.import_btn.clicked.connect(self.import_heightmap)
        io_layout.addWidget(self.import_btn)
        self.export_btn = QPushButton("💾 Export H-Map")
        self.export_btn.clicked.connect(self.export_heightmap)
        io_layout.addWidget(self.export_btn)
        sim_layout.addLayout(io_layout)
        
        state_layout = QHBoxLayout()
        self.save_state_btn = QPushButton("💾 Save State")
        self.save_state_btn.clicked.connect(self.save_state)
        state_layout.addWidget(self.save_state_btn)
        self.load_state_btn = QPushButton("📂 Load State")
        self.load_state_btn.clicked.connect(self.load_state)
        state_layout.addWidget(self.load_state_btn)
        sim_layout.addLayout(state_layout)
        
        self.record_btn = QPushButton("● Record Timelapse")
        self.record_btn.clicked.connect(self.record_timelapse)
        sim_layout.addWidget(self.record_btn)
        
        speed_group = QGroupBox("Speed & Time")
        speed_layout = QVBoxLayout(speed_group)
        tab1_layout.addWidget(speed_group)
        self.speed_slider = add_slider(speed_layout, "Sim Speed (Steps/Frame)", 1, 10, 1)

        # --- TAB 2: Geology & Tectonics ---
        tab2_layout = create_tab("Geology & Tectonics")
        
        tect_group = QGroupBox("Tectonics & Isostasy")
        tect_layout = QVBoxLayout(tect_group)
        tab2_layout.addWidget(tect_group)
        
        self.uplift_slider = add_slider(tect_layout, "Tectonic Uplift", 0, 100, 0, 1000.0)
        self.te_slider = add_slider(tect_layout, "Elastic Thickness (Te) [Isostasy]", 1, 100, 20, 1.0, "Flexural Rigidity.")
        self.isostasy_check = QCheckBox("Enable Flexural Isostasy")
        self.isostasy_check.setChecked(False); tect_layout.addWidget(self.isostasy_check)
        
        fault_layout = QHBoxLayout()
        self.fault_slider = add_slider(fault_layout, "Fault Throw", 1, 50, 10, 10.0)
        self.fault_btn = QPushButton("⚡ Trigger Fault")
        self.fault_btn.clicked.connect(self.trigger_fault)
        fault_layout.addWidget(self.fault_btn)
        tect_layout.addLayout(fault_layout)
        
        strata_group = QGroupBox("3D Stratigraphy (Twist & Moores)")
        strata_layout = QVBoxLayout(strata_group)
        tab2_layout.addWidget(strata_group)
        
        self.dip_angle_slider = add_slider(strata_layout, "Strata Dip Angle (Deg)", 0, 90, 20, 1.0, "Tilt of geological strata.")
        self.dip_angle_slider.valueChanged.connect(self.update_geology)
        self.dip_dir_slider = add_slider(strata_layout, "Strata Dip Direction (Deg)", 0, 359, 90, 1.0, "Direction of strata tilt.")
        self.dip_dir_slider.valueChanged.connect(self.update_geology)
        
        ero_group = QGroupBox("Erosion Laws (SPL, Creep, Lateral)")
        ero_layout = QVBoxLayout(ero_group)
        tab2_layout.addWidget(ero_group)
        
        self.erosion_slider = add_slider(ero_layout, "Bedrock Erodibility (K) [SPL]", 0, 100, 40, 100.0, "Stream Power Law Erodibility. E = K * Q^m * S^n")
        self.shear_slider = add_slider(ero_layout, "Critical Shear Stress (τc)", 0, 100, 5, 1000.0, "Shields Criterion threshold.")
        self.creep_slider = add_slider(ero_layout, "Non-linear Creep (D) [Roering]", 0, 100, 10, 1000.0, "Non-linear Soil Creep.")
        self.lateral_slider = add_slider(ero_layout, "Lateral Erosion Rate [Howard]", 0, 100, 20, 1000.0, "Valley widening based on planform curvature.")
        
        self.thermal_check = QCheckBox("Enable Thermal Erosion & Landslides")
        self.thermal_check.setChecked(True); ero_layout.addWidget(self.thermal_check)
        self.creep_check = QCheckBox("Enable Non-linear Soil Creep")
        self.creep_check.setChecked(True); ero_layout.addWidget(self.creep_check)

        # --- TAB 3: Hydrology & Climate ---
        tab3_layout = create_tab("Hydrology & Climate")
        
        hydro_group = QGroupBox("Rainfall & Groundwater")
        hydro_layout = QVBoxLayout(hydro_group)
        tab3_layout.addWidget(hydro_group)
        
        self.rain_slider = add_slider(hydro_layout, "Global Rain", 0, 100, 0, 100.0)
        self.stochastic_check = QCheckBox("Enable Stochastic Storms (Tucker & Bras)")
        self.stochastic_check.setChecked(False); hydro_layout.addWidget(self.stochastic_check)
        self.infilt_slider = add_slider(hydro_layout, "Soil Infiltration", 0, 100, 10, 1000.0)
        self.evap_slider = add_slider(hydro_layout, "Evaporation", 0, 100, 5, 100.0)
        
        wind_group = QGroupBox("Aeolian (Wind) Erosion")
        wind_layout = QVBoxLayout(wind_group)
        tab3_layout.addWidget(wind_group)
        
        self.wind_str_slider = add_slider(wind_layout, "Wind Strength", 0, 100, 0, 100.0)
        self.wind_dir_slider = add_slider(wind_layout, "Wind Direction (Deg)", 0, 359, 90, 1.0)
        
        bio_group = QGroupBox("Biosphere & Cryosphere")
        bio_layout = QVBoxLayout(bio_group)
        tab3_layout.addWidget(bio_group)
        
        self.veg_check = QCheckBox("Enable Vegetation & Root Cohesion")
        self.veg_check.setChecked(True); bio_layout.addWidget(self.veg_check)
        self.snow_check = QCheckBox("Enable Snow & Glaciers")
        self.snow_check.setChecked(True); bio_layout.addWidget(self.snow_check)
        self.advection_check = QCheckBox("Enable Sediment Advection")
        self.advection_check.setChecked(True); bio_layout.addWidget(self.advection_check)

        # --- TAB 4: Visualization & Tools ---
        tab4_layout = create_tab("Visualization & Tools")
        
        view_group = QGroupBox("View Modes & Biomes")
        view_layout = QVBoxLayout(view_group)
        tab4_layout.addWidget(view_group)
        
        view_lbl = QLabel("View Mode:"); view_layout.addWidget(view_lbl)
        self.view_combo = QComboBox()
        self.view_combo.addItems(["Shaded Relief", "Multi-Layer", "Bedrock Geology", "Heightmap", "Slope Map", "Vegetation", "Alluvium Thickness"])
        self.view_combo.currentTextChanged.connect(self.change_view_mode)
        view_layout.addWidget(self.view_combo)
        
        pal_lbl = QLabel("Biome Palette:"); view_layout.addWidget(pal_lbl)
        self.pal_combo = QComboBox()
        self.pal_combo.addItems(["Verdant", "Arid", "Arctic"])
        self.pal_combo.currentTextChanged.connect(self.change_palette)
        view_layout.addWidget(self.pal_combo)
        
        self.shadow_check = QCheckBox("Enable Soft Horizon Shadows")
        self.shadow_check.setChecked(True); self.shadow_check.stateChanged.connect(lambda: self.canvas.update())
        view_layout.addWidget(self.shadow_check)
        self.haze_check = QCheckBox("Enable Atmospheric Valley Fog")
        self.haze_check.setChecked(True); self.haze_check.stateChanged.connect(lambda: self.canvas.show_haze = self.haze_check.isChecked(); self.canvas.update())
        view_layout.addWidget(self.haze_check)
        self.contour_check = QCheckBox("Show Topographic Contours")
        self.contour_check.setChecked(True); self.contour_check.stateChanged.connect(lambda: self.canvas.update())
        view_layout.addWidget(self.contour_check)
        self.flow_check = QCheckBox("Show Flow Direction Vectors")
        self.flow_check.stateChanged.connect(lambda: self.canvas.update())
        view_layout.addWidget(self.flow_check)
        self.particle_check = QCheckBox("Show Flow Particles")
        self.particle_check.setChecked(True); self.particle_check.stateChanged.connect(lambda: self.canvas.update())
        view_layout.addWidget(self.particle_check)
        self.sun_slider = add_slider(view_layout, "Sun Angle", 0, 360, 45, 1.0)
        self.sun_slider.valueChanged.connect(lambda v: self.canvas.update())
        
        tools_group = QGroupBox("Terrain Tools & Camera")
        tools_layout = QVBoxLayout(tools_group)
        tab4_layout.addWidget(tools_group)
        
        self.sea_slider = add_slider(tools_layout, "Sea Level Raise", 0, 100, 0, 100.0)
        self.sea_slider.valueChanged.connect(self.update_sea_level)
        self.brush_slider = add_slider(tools_layout, "Brush Size", 5, 100, 30)
        self.brush_slider.valueChanged.connect(self.update_brush)
        
        brush_lbl = QLabel("Left-Click Brush Mode:"); tools_layout.addWidget(brush_lbl)
        self.brush_combo = QComboBox()
        self.brush_combo.addItems(["Raise Terrain", "Lower Terrain", "Smooth Terrain", "Rain", "Water Bomb"])
        self.brush_combo.currentTextChanged.connect(self.change_brush_mode)
        tools_layout.addWidget(self.brush_combo)
        
        self.profile_btn = QPushButton("Measure Cross-Section Profile")
        self.profile_btn.setCheckable(True); self.profile_btn.toggled.connect(self.toggle_profile_tool)
        tools_layout.addWidget(self.profile_btn)
        
        self.reset_view_btn = QPushButton("Reset Camera View")
        self.reset_view_btn.clicked.connect(self.reset_view)
        tools_layout.addWidget(self.reset_view_btn)

        # --- TAB 5: Data & Analytics ---
        tab5_layout = create_tab("Data & Analytics")
        
        data_group = QGroupBox("Live Elevation Histogram")
        data_layout = QVBoxLayout(data_group)
        tab5_layout.addWidget(data_group)
        
        self.histogram = HistogramWidget()
        data_layout.addWidget(self.histogram)
        
        self.export_npy_btn = QPushButton("📊 Export Raw Data (.npy)")
        self.export_npy_btn.clicked.connect(self.export_npy)
        tab5_layout.addWidget(self.export_npy_btn)
        
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.fps_timer = QElapsedTimer(); self.fps_timer.start()
        self.frame_count = 0; self.hist_timer = QElapsedTimer(); self.hist_timer.start()
        
        self.params = {'rain': 0.0, 'erosion': 0.4, 'shear': 0.005, 'creep': 0.01, 'lateral': 0.02, 'te': 20, 'evap': 0.05, 'uplift': 0.0, 'infilt': 0.01, 'wind_str': 0.0, 'wind_dir': 90}
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.sim_step)
        self.update_params()
        self.toggle_timer()

    def show_profile_dialog(self, t, w, s, g):
        self.profile_dialog.set_data(t, w, s, g)
        self.profile_dialog.show(); self.profile_dialog.raise_()

    def update_inspector_data(self, gx, gy):
        t = self.sim.terrain[gy, gx]; w = self.sim.water[gy, gx]; s = self.sim.sediment[gy, gx]
        v = self.sim.vegetation[gy, gx]; g = self.sim.groundwater[gy, gx]; m = self.sim.moisture[gy, gx]
        st = self.sim.sediment_thickness[gy, gx]; hard = self.sim.hardness[gy, gx]
        vel_mag = np.sqrt(self.sim.vel_x[gy, gx]**2 + self.sim.vel_y[gy, gx]**2)
        shear = vel_mag * w
        msg = f"Inspect [{gx},{gy}]: Elev={t:.3f} | Sed Thick={st:.3f} | Hard={hard:.2f} | Water={w:.3f} | Shear={shear:.4f}"
        if not self.timer.isActive(): self.status_bar.showMessage(msg, 0)

    def toggle_profile_tool(self, checked):
        if checked:
            self.canvas.tool_mode = "Profile"; self.profile_btn.setText("Drawing Profile... (Click & Drag)")
        else:
            self.canvas.tool_mode = "Brush"; self.profile_btn.setText("Measure Cross-Section Profile")
            self.canvas.profile_start = None; self.canvas.profile_end = None
            self.canvas.update()

    def reset_view(self):
        self.canvas.zoom = 1.0; self.canvas.pan_x = 0.0; self.canvas.pan_y = 0.0
        self.canvas.update()

    def change_view_mode(self, mode): self.canvas.view_mode = mode; self.canvas.update()
    def change_palette(self, pal): self.canvas.palette_mode = pal; self.canvas.update()
    def change_brush_mode(self, mode): self.canvas.brush_mode = mode
    def update_brush(self): self.canvas.brush_radius = self.brush_slider.value()
    def update_sea_level(self): self.sim.set_sea_level(self.sea_slider.value() / 100.0); self.canvas.update()

    def update_geology(self):
        self.sim.dip_angle = self.dip_angle_slider.value()
        self.sim.dip_dir = self.dip_dir_slider.value()
        self.sim._update_3d_hardness()
        self.canvas.update()

    def trigger_fault(self):
        self.sim.apply_fault(self.fault_slider.value())
        self.canvas.update()

    def toggle_timer(self):
        if self.timer.isActive():
            self.timer.stop(); self.start_btn.setText("▶ Start / Pause Sim")
        else:
            self.timer.start(16); self.start_btn.setText("⏸ Pause Sim")
            
    def reset_sim(self, preset="Mountains"):
        self.sim = ErosionSimulation(256, 256, preset=preset)
        self.sim.dip_angle = self.dip_angle_slider.value()
        self.sim.dip_dir = self.dip_dir_slider.value()
        self.sim._update_3d_hardness()
        self.canvas.sim = self.sim; self.canvas.update()
        
    def import_heightmap(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Heightmap", "", "Image Files (*.png *.jpg *.bmp)")
        if path:
            q_img = QImage(path)
            if q_img.isNull(): return
            q_img = q_img.convertToFormat(QImage.Format_Grayscale8).scaled(256, 256, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
            ptr = q_img.bits(); ptr.setsize(q_img.sizeInBytes())
            self.sim.load_heightmap(np.frombuffer(ptr, dtype=np.uint8).reshape(256, 256).astype(np.float32) / 255.0)
            self.canvas.update()

    def export_heightmap(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Heightmap", "", "PNG Files (*.png)")
        if path:
            if not path.endswith('.png'): path += '.png'
            t = self.sim.terrain
            t_norm = (t - t.min()) / (t.max() - t.min() + 1e-5)
            QImage((t_norm * 255).astype(np.uint8).data, self.sim.width, self.sim.height, self.sim.width, QImage.Format_Grayscale8).save(path, "PNG")

    def export_npy(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Raw NumPy Array", "", "NumPy Array (*.npy)")
        if path:
            if not path.endswith('.npy'): path += '.npy'
            np.save(path, self.sim.terrain)

    def save_state(self):
        path, _ = QFileDialog.getSaveFileName(self, "Save Simulation State", "", "NPZ Archive (*.npz)")
        if path:
            if not path.endswith('.npz'): path += '.npz'
            np.savez(path, terrain=self.sim.terrain, bedrock=self.sim.bedrock, sediment_thickness=self.sim.sediment_thickness, 
                     water=self.sim.water, sediment=self.sim.sediment, vegetation=self.sim.vegetation, 
                     snow=self.sim.snow, groundwater=self.sim.groundwater, moisture=self.sim.moisture, hardness=self.sim.hardness)

    def load_state(self):
        path, _ = QFileDialog.getOpenFileName(self, "Load Simulation State", "", "NPZ Archive (*.npz)")
        if path:
            data = np.load(path)
            self.sim.terrain = data['terrain']; self.sim.bedrock = data['bedrock']; self.sim.sediment_thickness = data['sediment_thickness']
            self.sim.water = data['water']; self.sim.sediment = data['sediment']; self.sim.vegetation = data['vegetation']
            self.sim.snow = data['snow']; self.sim.groundwater = data['groundwater']; self.sim.moisture = data['moisture']
            if 'hardness' in data: self.sim.hardness = data['hardness']
            self.canvas.update()

    def record_timelapse(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder to Save Frames")
        if not folder: return
        self.status_bar.showMessage("Recording timelapse...", 0)
        app.processEvents()
        for i in range(100):
            self.sim.step(
                rain_rate=self.params['rain'], erosion_rate=self.params['erosion'], 
                evaporation_rate=self.params['evap'], uplift_rate=self.params['uplift'],
                thermal_active=self.thermal_check.isChecked(), advect_active=self.advection_check.isChecked(),
                veg_active=self.veg_check.isChecked(), snow_active=self.snow_check.isChecked(),
                infilt_rate=self.params['infilt'], wind_strength=self.params['wind_str'], wind_dir=self.params['wind_dir'],
                creep_active=self.creep_check.isChecked(), creep_rate=self.params['creep'],
                shear_threshold=self.params['shear'], isostasy_active=self.isostasy_check.isChecked(), te_val=self.params['te'],
                lateral_ero_rate=self.params['lateral'], stochastic_rain=self.stochastic_check.isChecked()
            )
            self.canvas.update_particles(); self.canvas.update()
            app.processEvents()
            self.canvas.grab().save(os.path.join(folder, f"frame_{i:04d}.png"), "PNG")
        self.status_bar.showMessage(f"Timelapse saved to {folder}", 5000)

    def update_params(self):
        self.params['rain'] = self.rain_slider.value() / 10000.0
        self.params['erosion'] = self.erosion_slider.value() / 100.0
        self.params['shear'] = self.shear_slider.value() / 1000.0
        self.params['creep'] = self.creep_slider.value() / 1000.0
        self.params['lateral'] = self.lateral_slider.value() / 1000.0
        self.params['te'] = self.te_slider.value()
        self.params['evap'] = self.evap_slider.value() / 100.0
        self.params['uplift'] = self.uplift_slider.value() / 10000.0
        self.params['infilt'] = self.infilt_slider.value() / 1000.0
        self.params['wind_str'] = self.wind_str_slider.value() / 100.0
        self.params['wind_dir'] = self.wind_dir_slider.value()
        self.canvas.sun_angle = self.sun_slider.value()
        self.canvas.show_shadows = self.shadow_check.isChecked()

    def sim_step(self):
        self.update_params()
        if self.timer.isActive():
            steps = self.speed_slider.value()
            for _ in range(steps):
                self.sim.step(
                    rain_rate=self.params['rain'], erosion_rate=self.params['erosion'], 
                    evaporation_rate=self.params['evap'], thermal_active=self.thermal_check.isChecked(),
                    advect_active=self.advection_check.isChecked(), veg_active=self.veg_check.isChecked(),
                    snow_active=self.snow_check.isChecked(), uplift_rate=self.params['uplift'],
                    infilt_rate=self.params['infilt'], wind_strength=self.params['wind_str'], wind_dir=self.params['wind_dir'],
                    creep_active=self.creep_check.isChecked(), creep_rate=self.params['creep'],
                    shear_threshold=self.params['shear'], isostasy_active=self.isostasy_check.isChecked(), te_val=self.params['te'],
                    lateral_ero_rate=self.params['lateral'], stochastic_rain=self.stochastic_check.isChecked()
                )
            self.canvas.update_particles()
        
        self.canvas.update()
        self.frame_count += 1
        
        if self.hist_timer.hasExpired(1000):
            t_norm = (self.sim.terrain - self.sim.terrain.min()) / (self.sim.terrain.max() - self.sim.terrain.min() + 1e-5)
            self.histogram.set_data(t_norm)
            self.hist_timer.restart()
        
        if self.fps_timer.hasExpired(1000):
            fps = self.frame_count
            t_avg = np.mean(self.sim.terrain); w_vol = np.sum(self.sim.water); g_vol = np.sum(self.sim.groundwater)
            self.status_bar.showMessage(f"FPS: {fps} | Steps/F: {self.speed_slider.value()} | Avg H: {t_avg:.2f} | Surf H2O: {w_vol:.0f} | Ground H2O: {g_vol:.0f}", 0)
            self.frame_count = 0; self.fps_timer.restart()

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())