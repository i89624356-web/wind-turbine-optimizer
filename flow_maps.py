"""Wind-speed field maps (2x2 analysis panel) built from the BEM induction profile."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d

import blade_config as cfg
from airfoil import AirfoilParams
from bem import BladeDesign, solve_bem


class WakeField:
    def __init__(self, wind_speed, radius, thickness, camber, twist_root, tsr):
        airfoil = AirfoilParams(max_camber=camber, camber_pos=0.4 if camber > 0 else 0.0,
                                thickness=thickness)
        c_root, c_tip = cfg.chords(radius)
        blade = BladeDesign(radius=radius, hub_radius=radius * cfg.HUB_RATIO, num_blades=cfg.NUM_BLADES,
                            twist_root=twist_root, twist_tip=cfg.TWIST_TIP,
                            chord_root=c_root, chord_tip=c_tip, airfoil=airfoil)
        res = solve_bem(blade, wind_speed, tsr)

        self.V, self.R = wind_speed, radius
        self.rd = np.linspace(0, 2.2 * radius, 441)
        # Annulus-averaged induction = blade-local induction x Prandtl tip/hub loss factor.
        r, a_loc = res.r_sections, np.nan_to_num(res.a_sections)
        phi = np.arctan2(1 - a_loc, tsr * r / radius * (1 + np.nan_to_num(res.a_prime_sections)))
        sin_phi = np.maximum(np.abs(np.sin(phi)), 1e-3)
        f_tip = 2 / np.pi * np.arccos(np.exp(-1.5 * (radius - r) / (r * sin_phi)))
        f_hub = 2 / np.pi * np.arccos(np.exp(-1.5 * (r - blade.hub_radius) / (blade.hub_radius * sin_phi)))
        a = np.clip(a_loc * f_tip * f_hub, 0.0, 0.45)
        a = np.interp(self.rd, r, a, left=0.0, right=0.0)
        # Smooth the edges a little, standing in for the mixing layer a real wake has.
        self.a = gaussian_filter1d(a, sigma=0.04 * radius / (self.rd[1] - self.rd[0]))

        in_disc = self.rd <= radius
        w = self.rd[in_disc]
        integ = lambda f: float(np.sum((f[1:] + f[:-1]) / 2 * np.diff(w)))
        self.wake_mean = wind_speed * integ((1 - 2 * self.a[in_disc]) * w) / integ(w)
        self.wake_min = wind_speed * (1 - 2 * self.a.max())

    def _profile(self, x):
        """Radius reached at station x by each disc radius, and the speed ratio there."""
        u = 1 - self.a * (1 + x / np.hypot(x, self.R))
        f = 2 * self.rd * (1 - self.a) / u
        area = np.concatenate([[0], np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(self.rd))])
        return np.sqrt(area), u

    def speed(self, x, r):
        r_map, u = self._profile(x)
        return self.V * np.interp(r, r_map, u, right=1.0)

    def side_slice(self, xs, ys):
        return np.column_stack([self.speed(x, np.abs(ys)) for x in xs])

    def cross_section(self, x, ys, zs):
        yy, zz = np.meshgrid(ys, zs)
        return self.speed(x, np.hypot(yy, zz))


def _info_box(ax, text):
    ax.text(0.03, 0.96, text, transform=ax.transAxes, va="top", ha="left", fontsize=10,
            fontweight="bold", bbox=dict(facecolor="white", edgecolor="black", linewidth=0.8))


def _key(ax, handles):
    ax.legend(handles=handles, loc="lower left", ncol=len(handles), fontsize=8.5, framealpha=1.0,
              facecolor="#d9d9d9", edgecolor="black", borderaxespad=0.6, handletextpad=0.4,
              columnspacing=1.0)


@plt.rc_context({"axes.grid": False, "font.size": 11.5})
def plot_flow_maps(wind_speed, radius, thickness, camber, twist_root, tsr, cp):
    wf = WakeField(wind_speed, radius, thickness, camber, twist_root, tsr)
    R, D = radius, 2 * radius
    px = 0.08 * R

    xs = np.arange(-2 * R, 6 * R + px, px)
    ys = np.arange(-1.8 * R, 1.8 * R + px, px)
    side = wf.side_slice(xs, ys)
    disc = wf.cross_section(0.0, ys, ys)
    wake = wf.cross_section(2 * D, ys, ys)

    vmin = min(wf.wake_min, 0.9 * wind_speed)
    vmax = wind_speed + 0.1 * (wind_speed - vmin)
    kw = dict(cmap="jet", vmin=vmin, vmax=vmax, shading="nearest")
    levels = np.linspace(vmin, wind_speed, 6)[1:-1]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))
    fig.suptitle(
        f"풍속 {wind_speed:.1f} m/s · 날개 길이 {radius:.1f} m · 두께 {thickness:.2f} · 곡률 {camber:.2f} · "
        f"비틀림 {twist_root:.0f}° · TSR {tsr:.1f} · Cp {cp:.3f}",
        fontsize=10.5, y=0.985)

    rotor = Line2D([0], [0], color="black", lw=3, label="회전면")
    hub = Line2D([0], [0], marker="o", color="none", markerfacecolor="white",
                 markeredgecolor="black", markersize=7, label="허브")
    ring = Line2D([0], [0], color="magenta", lw=2, label="날개 끝 원")
    iso = Line2D([0], [0], color="gray", lw=1.5, label="등속선")

    ax = axes[0, 0]
    im = ax.pcolormesh(xs, ys, side, **kw)
    ax.plot([0, 0], [-R, R], color="black", lw=3)
    ax.plot(0, 0, "o", mfc="white", mec="black", ms=7)
    ax.set_title("측면 단면 풍속 분포", fontsize=13, fontweight="bold")
    _info_box(ax, f"불어오는 바람: {wind_speed:.1f} m/s\n터빈 뒤 평균: {wf.wake_mean:.1f} m/s "
                  f"({(1 - wf.wake_mean / wind_speed) * 100:.0f}% 감소)")
    _key(ax, [rotor, hub])

    ax = axes[0, 1]
    ax.pcolormesh(xs, ys, side, **kw)
    ax.contour(xs, ys, side, levels=levels, colors="gray", linewidths=1.3)
    ax.plot([0, 0], [-R, R], color="black", lw=3)
    ax.plot(0, 0, "o", mfc="white", mec="black", ms=7)
    ax.set_title("측면 단면 등속선 분석", fontsize=13, fontweight="bold")
    _info_box(ax, f"터빈 뒤 최저: {wf.wake_min:.1f} m/s")
    _key(ax, [rotor, iso])

    th = np.linspace(0, 2 * np.pi, 200)
    for ax, field, title, note in [
        (axes[1, 0], disc, "회전면 단면 (터빈 위치)", "정면에서 본 모습"),
        (axes[1, 1], wake, f"후류 단면 (터빈 뒤 {2 * D:.0f} m)", "정면에서 본 모습"),
    ]:
        ax.pcolormesh(ys, ys, field, **kw)
        ax.contour(ys, ys, field, levels=levels, colors="gray", linewidths=1.3)
        ax.plot(R * np.cos(th), R * np.sin(th), color="magenta", lw=2)
        ax.plot(0, 0, "o", mfc="white", mec="black", ms=7)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_aspect("equal")
        _info_box(ax, note)
        _key(ax, [ring, iso])
        ax.set_xlabel("좌우 거리 (m)", fontsize=10)
        ax.set_ylabel("높이 (m)", fontsize=10)

    for ax in axes[0]:
        ax.set_xlabel("바람 방향 거리 (m)", fontsize=10)
        ax.set_ylabel("높이 (m)", fontsize=10)
    for ax in axes.flat:
        ax.grid(True, color="black", linestyle="--", linewidth=0.4, alpha=0.45)
        ax.tick_params(labelsize=9)

    fig.tight_layout(rect=(0, 0.1, 1, 0.975))
    for col in range(2):
        top = axes[0, col].get_position()
        cax = fig.add_axes([top.x0, 0.06, top.width, 0.018])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.set_label("풍속 (m/s)", fontsize=10)
        cb.ax.tick_params(labelsize=9)
    return fig, wf.wake_mean
