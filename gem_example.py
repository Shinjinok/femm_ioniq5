import numpy as np
import gym_electric_motor as gem


class PICurrentController:
    def __init__(self, kp_d, ki_d, kp_q, ki_q, dt, u_limit=1.0, anti_windup=True):
        self.kp_d, self.ki_d = kp_d, ki_d
        self.kp_q, self.ki_q = kp_q, ki_q
        self.dt = dt
        self.u_limit = u_limit
        self.anti_windup = anti_windup
        self.int_d = 0.0
        self.int_q = 0.0

    def reset(self):
        self.int_d = 0.0
        self.int_q = 0.0

    def _step_axis(self, err, kp, ki, integ):
        p_term = kp * err
        candidate_int = integ + err * self.dt
        raw_out = p_term + ki * candidate_int
        sat_out = np.clip(raw_out, -self.u_limit, self.u_limit)

        if self.anti_windup and raw_out != sat_out:
            if (raw_out > self.u_limit and err > 0) or (raw_out < -self.u_limit and err < 0):
                candidate_int = integ
                sat_out = np.clip(p_term + ki * candidate_int, -self.u_limit, self.u_limit)

        return sat_out, candidate_int

    def step(self, i_sd_ref, i_sq_ref, i_sd, i_sq):
        err_d = i_sd_ref - i_sd
        err_q = i_sq_ref - i_sq

        u_d, self.int_d = self._step_axis(err_d, self.kp_d, self.ki_d, self.int_d)
        u_q, self.int_q = self._step_axis(err_q, self.kp_q, self.ki_q, self.int_q)
        return np.array([u_d, u_q], dtype=np.float32)


def dq_to_abc(u_d, u_q, theta_e):
    """역 Park + 역 Clarke 변환 (진폭 불변 기준)"""
    cos_t = np.cos(theta_e)
    sin_t = np.sin(theta_e)
    u_alpha = cos_t * u_d - sin_t * u_q
    u_beta = sin_t * u_d + cos_t * u_q

    u_a = u_alpha
    u_b = -0.5 * u_alpha + (np.sqrt(3.0) / 2.0) * u_beta
    u_c = -0.5 * u_alpha - (np.sqrt(3.0) / 2.0) * u_beta
    return np.array([u_a, u_b, u_c], dtype=np.float32)


env = gem.make("Cont-CC-PMSM-v0")

state_names = env.get_wrapper_attr("state_names")
ref_names = env.get_wrapper_attr("reference_names")
idx_isd = state_names.index("i_sd")
idx_isq = state_names.index("i_sq")
ref_isd = ref_names.index("i_sd")
ref_isq = ref_names.index("i_sq")

# 전기각 상태("epsilon")가 state_names에 있는지 확인
has_epsilon = "epsilon" in state_names
idx_eps = state_names.index("epsilon") if has_epsilon else None
idx_omega = state_names.index("omega") if "omega" in state_names else None

state_limits = env.get_wrapper_attr("limits")
action_limits = env.action_space.high
dt = env.get_wrapper_attr("physical_system").tau

# PI 출력 상한: 정규화 액션 범위에 맞춰 설정
controller = PICurrentController(
    kp_d=5.0,
    ki_d=500.0,
    kp_q=5.0,
    ki_q=500.0,
    dt=dt,
    u_limit=float(np.max(action_limits)),
)

obs, info = env.reset()
controller.reset()
theta_e = 0.0

for _ in range(1000):
    state_norm, ref_norm = obs

    i_sd = state_norm[idx_isd] * state_limits[idx_isd]
    i_sq = state_norm[idx_isq] * state_limits[idx_isq]
    i_sd_ref = ref_norm[ref_isd] * state_limits[idx_isd]
    i_sq_ref = ref_norm[ref_isq] * state_limits[idx_isq]

    if has_epsilon:
        # 정규화 epsilon이 [-1, 1] 또는 [0, 1] 범위일 수 있으므로 물리 각도 확인
        theta_e = float(state_norm[idx_eps] * state_limits[idx_eps])
    elif idx_omega is not None:
        omega_elec = float(state_norm[idx_omega] * state_limits[idx_omega])
        theta_e = (theta_e + omega_elec * dt) % (2.0 * np.pi)

    u_dq = controller.step(i_sd_ref, i_sq_ref, i_sd, i_sq)
    u_abc = dq_to_abc(u_dq[0], u_dq[1], theta_e)

    # action_space 차원(3,)과 일치시킨 뒤 클리핑
    action = np.clip(u_abc, env.action_space.low, env.action_space.high)

    obs, reward, terminated, truncated, info = env.step(action)
    env.render()

    if terminated or truncated:
        obs, info = env.reset()
        controller.reset()
        theta_e = 0.0

env.close()
input("Press Enter to exit...")