# Physics-final-project
final project

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# =========================
# Falling Rod Simulation
# x-axis: rod angle theta
# y-axis: horizontal position of bottom end O
# =========================

class FallingRodSimulation:
    def __init__(self, L=0.254, m=0.0554, theta0_deg=75.0, mu_s=0.27, mu_k=0.20):
        self.L = L
        self.m = m
        self.g = 9.81
        self.theta0 = np.radians(theta0_deg)
        self.theta0_deg = theta0_deg
        self.mu_s = mu_s
        self.mu_k = mu_k

    def no_slip_dynamics(self, t, state):
        """
        No-slip motion.
        theta decreases as the rod falls.
        omega is defined as clockwise angular speed, so dtheta/dt = -omega.
        """
        theta, omega = state

        alpha = (3 * self.g / (2 * self.L)) * np.cos(theta)

        dtheta_dt = -omega
        domega_dt = alpha

        return [dtheta_dt, domega_dt]

    def no_slip_forces(self, theta):
        """
        Required friction force f and normal force N during no-slip motion.
        These equations come from the falling rod theory.
        """
        f = (self.m * self.g / 4) * (
            9 * np.cos(theta) * np.sin(theta)
            - 6 * np.sin(self.theta0) * np.cos(theta)
        )

        N = (self.m * self.g / 4) * (
            1
            + 9 * np.sin(theta)**2
            - 6 * np.sin(self.theta0) * np.sin(theta)
        )

        return f, N

    def slip_dynamics(self, t, state, q_initial):
        """
        Slip motion.
        State variables:
        theta: rod angle
        omega: clockwise angular speed
        xO: horizontal position of bottom end O
        vO: horizontal velocity of bottom end O
        """
        theta, omega, xO, vO = state

        # Direction of kinetic friction.
        # If vO > 0, bottom end moves right, so friction acts left.
        # If vO < 0, bottom end moves left, so friction acts right.
        if abs(vO) < 1e-8:
            q = q_initial
        else:
            q = -self.mu_k * np.sign(vO)

        # q = f / N
        # From Newton-Euler equations after slipping begins:
        D = np.cos(theta) - q * np.sin(theta)

        # Avoid division by zero
        if abs(D) < 1e-8:
            D = 1e-8

        b = 1 / (3 * D)

        alpha = (
            (2 * self.g / self.L) - omega**2 * np.sin(theta)
        ) / (
            np.cos(theta) + b
        )

        # Normal force from torque equation
        N = self.m * self.L * alpha / (6 * D)

        # Horizontal acceleration of bottom end O
        aO = (q * N / self.m) - (self.L / 2) * (
            alpha * np.sin(theta) - omega**2 * np.cos(theta)
        )

        dtheta_dt = -omega
        domega_dt = alpha
        dxO_dt = vO
        dvO_dt = aO

        return [dtheta_dt, domega_dt, dxO_dt, dvO_dt]

    def run(self):
        # ==================================================
        # 0. 초기 상태에서 즉시 미끄러지는지 먼저 검사 (26도처럼 낮은 각도 해결)
        # ==================================================
        f_init, N_init = self.no_slip_forces(self.theta0)
        
        # 놓자마자 요구 마찰력이 최대 정지마찰력보다 크다면?
        if abs(f_init) > self.mu_s * N_init:
            print(f"Slipping begins IMMEDIATELY at release (theta = {self.theta0_deg} degrees)")
            
            # No-slip(1단계) 과정을 통째로 건너뛰고 빈 배열 처리
            theta_no_slip = np.array([])
            xO_no_slip = np.array([])
            
            # 바로 Slip(2단계) 시작 조건으로 설정
            theta_slip_start = self.theta0
            omega_slip_start = 0.0
            t_slip_start = 0.0
            f_req = f_init
            
            # 초기 운동 마찰력 방향 설정
            q_initial = self.mu_k * np.sign(f_req)
            vO_initial = -np.sign(f_req) * 1e-6

        else:
            # 1단계 (No-slip) 시뮬레이션
            def slip_event(t, state):
                theta, omega = state
                f, N = self.no_slip_forces(theta)
                return self.mu_s * N - abs(f)

            slip_event.terminal = True
            slip_event.direction = -1

            def ground_event_no_slip(t, state):
                return state[0]
            ground_event_no_slip.terminal = True
            ground_event_no_slip.direction = -1

            sol_no_slip = solve_ivp(
                self.no_slip_dynamics, (0, 2.0), [self.theta0, 0.0],
                events=[slip_event, ground_event_no_slip], max_step=0.001
            )

            theta_no_slip = sol_no_slip.y[0]
            xO_no_slip = np.zeros_like(theta_no_slip)

            if sol_no_slip.t_events[0].size == 0:
                print("No slipping occurred before the rod reached the ground.")
                self.plot(theta_no_slip, xO_no_slip)
                return
            else:
                theta_slip_start = sol_no_slip.y[0, -1]
                omega_slip_start = sol_no_slip.y[1, -1]
                t_slip_start = sol_no_slip.t[-1]
                f_req, N_req = self.no_slip_forces(theta_slip_start)
                q_initial = self.mu_k * np.sign(f_req)
                vO_initial = -np.sign(f_req) * 1e-6
                print(f"Slipping begins at theta ≈ {np.degrees(theta_slip_start):.2f} degrees")

        # ==================================================
        # 2단계 (Slip) 시뮬레이션 (공통)
        # ==================================================
        initial_slip_state = [theta_slip_start, omega_slip_start, 0.0, vO_initial]

        def ground_event_slip(t, state):
            return state[0]
        ground_event_slip.terminal = True
        ground_event_slip.direction = -1

        sol_slip = solve_ivp(
            lambda t, y: self.slip_dynamics(t, y, q_initial),
            (t_slip_start, 2.0), initial_slip_state,
            events=ground_event_slip, max_step=0.001
        )

        theta_slip = sol_slip.y[0]
        xO_slip = sol_slip.y[2]

        theta_total = np.concatenate([theta_no_slip, theta_slip[1:]]) if len(theta_no_slip) > 0 else theta_slip
        xO_total = np.concatenate([xO_no_slip, xO_slip[1:]]) if len(xO_no_slip) > 0 else xO_slip

        self.plot(theta_total, xO_total)

    def plot(self, theta, xO):
        theta_deg = np.degrees(theta)

        plt.figure(figsize=(8, 6))

        plt.plot(theta_deg, xO * 100, linewidth=2.5, label="Bottom end position")

        plt.axhline(0, linestyle="--", linewidth=1)

        plt.xlabel(r"Rod angle $\theta$ (degrees)")
        plt.ylabel("Horizontal position of bottom end O (cm)")
        plt.title(
            rf"Bottom End Position vs Rod Angle "
            rf"($\theta_0={self.theta0_deg}^\circ$, $\mu_s={self.mu_s}$)"
        )

        plt.grid(True)
        plt.legend()

        # Make x-axis go from initial angle to 0 degrees
        plt.xlim(self.theta0_deg, 0)

        plt.tight_layout()

        # Save figure for LaTeX report
        plt.savefig("bottom_end_position_vs_angle.png", dpi=300)

        plt.show()


# =========================
# Run simulation
# =========================

sim = FallingRodSimulation(
    theta0_deg=6.0,
    mu_s=0.7,
    mu_k=0.33
)

sim.run()
