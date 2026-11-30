"""Mule UGV controller: slow down, stop 2 m before an obstacle, turn RIGHT by a
fixed angle (IMU), drive past it, turn back to the original heading, carry on."""
import math
from controller import Robot

MAX_VELOCITY = 52.36        # 500 RPM in rad/s
CRUISE = MAX_VELOCITY * 0.35
TURN_SPEED = MAX_VELOCITY * 0.5

STOP_DIST = 2.0             # stop this far from the obstacle (m)
SLOW_START = 4.0            # start slowing down here (m)
TURN_ANGLE = math.radians(60)   # how far to turn away from the obstacle
SIDE_DISTANCE = 1.6         # drive this far on the new heading (m) -> ~1.4 m sideways
PAST_DISTANCE = 2.5         # drive this far after turning back, to clear the box (m)
TURN_DIR = -1               # -1 = right, +1 = left
ANGLE_TOL = math.radians(4)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def main():
    robot = Robot()
    dt = int(robot.getBasicTimeStep())

    motors = {}
    for name in ['motor_fl', 'motor_fr', 'motor_rl', 'motor_rr']:
        m = robot.getDevice(name)
        m.setPosition(float('inf'))
        m.setVelocity(0.0)
        motors[name] = m

    ds_front = robot.getDevice('ds_front')
    ds_front.enable(dt)
    gps = robot.getDevice('gps')
    gps.enable(dt)
    imu = robot.getDevice('imu')
    imu.enable(dt)

    def drive(left, right):
        left = max(min(left, MAX_VELOCITY), -MAX_VELOCITY)
        right = max(min(right, MAX_VELOCITY), -MAX_VELOCITY)
        motors['motor_fl'].setVelocity(left)
        motors['motor_rl'].setVelocity(left)
        motors['motor_fr'].setVelocity(right)
        motors['motor_rr'].setVelocity(right)

    # Let the sensors produce their first valid readings
    robot.step(dt)

    st = {'state': 'CRUISE', 't0': robot.getTime(), 'p0': None,
          'yaw0': 0.0, 'target': 0.0}

    def go(new):
        st['state'] = new
        st['t0'] = robot.getTime()
        pos = gps.getValues()
        st['p0'] = (pos[0], pos[1])
        print("State:", new)

    def travelled():
        pos = gps.getValues()
        return math.hypot(pos[0] - st['p0'][0], pos[1] - st['p0'][1])

    def turn_to(target):
        """Spin toward a yaw target. Returns True when reached."""
        yaw = imu.getRollPitchYaw()[2]
        err = wrap(target - yaw)
        if abs(err) <= ANGLE_TOL:
            drive(0, 0)
            return True
        sgn = 1.0 if err > 0 else -1.0
        speed = TURN_SPEED * max(0.35, min(1.0, abs(err) / 0.5))
        drive(-speed * sgn, speed * sgn)
        return False

    go('CRUISE')
    print("Controller started")

    while robot.step(dt) != -1:
        now = robot.getTime()
        elapsed = now - st['t0']
        front = ds_front.getValue()
        s = st['state']

        if s == 'CRUISE':
            if front <= STOP_DIST:
                drive(0, 0)
                st['yaw0'] = imu.getRollPitchYaw()[2]
                st['target'] = wrap(st['yaw0'] + TURN_DIR * TURN_ANGLE)
                go('STOP')
            else:
                scale = (front - STOP_DIST) / (SLOW_START - STOP_DIST)
                scale = max(0.12, min(1.0, scale))
                drive(CRUISE * scale, CRUISE * scale)

        elif s == 'STOP':
            drive(0, 0)
            if elapsed >= 0.8:
                go('TURN_OUT')

        elif s == 'TURN_OUT':          # turn right by TURN_ANGLE
            if turn_to(st['target']) or elapsed > 6.0:
                drive(0, 0)
                go('DRIVE_SIDE')

        elif s == 'DRIVE_SIDE':        # move sideways, away from the obstacle
            if front < 0.6 or travelled() >= SIDE_DISTANCE or elapsed > 8.0:
                drive(0, 0)
                go('TURN_BACK')
            else:
                drive(CRUISE * 0.7, CRUISE * 0.7)

        elif s == 'TURN_BACK':         # face the original heading again
            if turn_to(st['yaw0']) or elapsed > 6.0:
                drive(0, 0)
                go('DRIVE_PAST')

        elif s == 'DRIVE_PAST':        # drive past the obstacle, then resume
            if front < 0.8:
                drive(0, 0)
                st['yaw0'] = imu.getRollPitchYaw()[2]
                st['target'] = wrap(st['yaw0'] + TURN_DIR * TURN_ANGLE)
                go('STOP')
            elif travelled() >= PAST_DISTANCE or elapsed > 10.0:
                go('CRUISE')
            else:
                drive(CRUISE * 0.7, CRUISE * 0.7)


if __name__ == '__main__':
    main()
