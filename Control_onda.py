import mujoco
import mujoco.viewer
import numpy as np
import time
import serial

ser = serial.Serial("COM3", 115200, timeout=1)  # ajusta puerto
time.sleep(2)

# CARGAR MODELO
model = mujoco.MjModel.from_xml_path("right_hand.xml")
data = mujoco.MjData(model)

# JOINT (estado)
joint_name = "rh_WRJ1"
joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
qpos_index = model.jnt_qposadr[joint_id]

print(f"Joint {joint_name} index en qpos: {qpos_index}")

# ACTUADOR (movimiento)
actuator_name = "rh_A_WRJ1"
actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_name)

print(f"Actuator {actuator_name} index: {actuator_id}")

# PARÁMETROS
theta_ref = 0.0   # referencia

K_vib = 250
dead_zone = 0.02
max_vib = 255
alpha = 0.2

vib_prev = 0


# FUNCIÓN VIBRACIÓN
def compute_vibration(error, vib_prev):

    if abs(error) < dead_zone:
        vib = 0
    else:
        vib = K_vib * abs(error)

    vib = min(vib, max_vib)

    # suavizado
    vib_smooth = alpha * vib + (1 - alpha) * vib_prev

    return vib_smooth


last_send_time = 0
send_interval = 0.02  # 50 Hz

# LOOP SIMULACIÓN
with mujoco.viewer.launch_passive(model, data) as viewer:

    start = time.time()

    while viewer.is_running() and time.time() - start < 60:

        t = time.time() - start

        
        # GENERAR MOVIMIENTO (input artificial)
        theta_target = 0.3 * np.sin(2 * np.pi * 0.5 * t)

        # aplicar al actuador
        data.ctrl[actuator_id] = theta_target

        # avanzar simulación
        mujoco.mj_step(model, data)


        # ESTADO REAL (qpos)
        theta = data.qpos[qpos_index]

        # ERROR
        error = theta_ref - theta

        # VIBRACIÓN
        vib = compute_vibration(error, vib_prev)
        vib_prev = vib

        # DEBUG
        print(f"Theta: {theta:.4f} | Error: {error:.4f} | Vib: {vib:.2f}")
        current_time = time.time()

        if current_time - last_send_time > send_interval:
            ser.write(f"{int(vib)}\n".encode())
            last_send_time = current_time
        
        viewer.sync()