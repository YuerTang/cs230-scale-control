import numpy as np


class PID:
    def __init__(self, kp, ki, kd, target):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.target = np.array(target)
        self.integral_error = np.array([0.0, 0.0, 0.0])
        self.previous_error = None

    def reset(self, target=None):
        self.integral_error = np.array([0.0, 0.0, 0.0])
        self.previous_error = None
        if target is not None:
            self.target = np.array(target)

    def get_error(self):
        if self.previous_error is None:
            return 0.0
        return np.linalg.norm(self.previous_error)

    def update(self, current_pos, dt):
        current_pos = np.array(current_pos)
        error = self.target - current_pos

        P = self.kp * error

        self.integral_error += error * dt
        I = self.ki * self.integral_error

        if self.previous_error is None:
            D = np.array([0.0, 0.0, 0.0])
        else:
            D = self.kd * (error - self.previous_error) / dt

        self.previous_error = error

        return P + I + D
