import mujoco
import mujoco.viewer
import numpy as np
import time
import serial

# CONFIGURACIÓN SERIAL
ser = serial.Serial("COM3", 115200, timeout=1)  # Ajusta el puerto al ESP32
time.sleep(2)  # Esperar comunicación

# CARGA DEL MODELO
model = mujoco.MjModel.from_xml_path("scene_right.xml")
data = mujoco.MjData(model)

# CONFIGURACIÓN DE LA ARTICULACIÓN
joint_name = "rh_WRJ1"  # Flexión/Extensión de la muñeca
joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
qpos_index = model.jnt_qposadr[joint_id]

# PARÁMETROS DE VIBRACIÓN
theta_expected = 0.174533   # Ángulo esperado en radianes (10°)
K_vib = 250                 # Constante proporcional
dead_zone = 0.02            # Zona muerta para ignorar errores pequeños
max_vib = 255               # Vibración máxima
alpha = 0.2                 # Suavizado exponencial de vibración
vib_prev = 0

# FUNCIÓN VIBRACIÓN LINEAL
def compute_vibration_linear(error, K_vib, vib_prev, alpha):
    if abs(error) < dead_zone:
        vib = 0
    else:
        vib = K_vib * abs(error)
    vib = min(vib, max_vib)
    vib_smooth = alpha * vib + (1 - alpha) * vib_prev
    return vib_smooth

# SIMULACIÓN
last_send_time = 0
send_interval = 0.02  # 50 Hz

with mujoco.viewer.launch_passive(model, data) as viewer:
    start = time.time()

    while viewer.is_running() and time.time() - start < 60:

        # Leer valor del potenciómetro (simula EMG)
        if ser.in_waiting > 0:
            line = ser.readline().decode().strip()
            try:
                theta_ref = float(line)
            except ValueError:
                continue

        # Aplicar posición del potenciómetro a MuJoCo (simulación del usuario)
        data.ctrl[joint_id] = theta_ref
        mujoco.mj_step(model, data)

        # Ángulo actual en MuJoCo
        theta_actual = data.qpos[qpos_index]

        # Error lineal respecto al ángulo esperado
        error = theta_expected - theta_actual

        # Calcular vibración
        vib = compute_vibration_linear(error, K_vib, vib_prev, alpha)
        vib_prev = vib

        # Enviar vibración al ESP32
        current_time = time.time()
        if current_time - last_send_time > send_interval:
            ser.write(f"{int(vib)}\n".encode())
            last_send_time = current_time

        # Debug
        print(f"Theta_actual: {theta_actual:.4f} | Error: {error:.4f} | Vib: {vib:.2f}")

        viewer.sync()