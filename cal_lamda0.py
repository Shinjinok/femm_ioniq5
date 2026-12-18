import os
import shutil
import time
import subprocess
import csv
import sys
import socket
import glob
import numpy as np
import multiprocessing as mp
from multiprocessing import Pool
from ref_file3.femm import FemmSession
from tqdm import tqdm
from datetime import datetime

poles = 8                  # 극수
pole_pairs = poles // 2    # 극쌍수 (4)
CIRCUIT_NAMES = ["A", "B", "C"]
HEADLESS_MODE = True       # True: GUI 없이 FEMM 고속 실행

# 워커 프로세스 전역 변수
_worker_session = None
_worker_fem_path = None


def kill_lingering_femm():
    """기존에 열려 있거나 좀비로 남은 FEMM 프로세스들을 강제 종료"""
    for proc_name in ["femm.exe", "wfemm.exe", "femm_gui.exe"]:
        try:
            subprocess.run(
                ["taskkill", "/f", "/im", proc_name],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )
        except Exception:
            pass
    time.sleep(1.0)


def cleanup_working_files():
    """작업 중 생성된 model_working_worker_* 파일들을 일괄 삭제"""
    for temp_file in glob.glob("model_working_worker_*"):
        try:
            if os.path.exists(temp_file):
                os.remove(temp_file)
        except Exception:
            pass


def find_free_port():
    """운영체제(OS)로부터 현재 사용 가능한 빈 TCP 포트를 동적으로 할당받음"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('localhost', 0))
        return s.getsockname()[1]


def run_femm_zero_seq(session, i0_val, theta_mech_deg):
    """
    A, B, C 상에 동일한 영상분 전류 i0_val을 인가하고
    상별 쇄교자속, 영상분 쇄교자속 lambda_0, 토크를 반환합니다.
    """
    session.mi_setcurrent('A', float(i0_val))
    session.mi_setcurrent('B', float(i0_val))
    session.mi_setcurrent('C', float(i0_val))

    session.mi_modifyboundprop('slidingAirGap', 10, float(theta_mech_deg))
    session.mi_analyze(1)
    session.mi_loadsolution()

    lamda_abc = []
    for c_name in CIRCUIT_NAMES:
        prop = session.mo_getcircuitproperties(c_name)
        lamda_abc.append(prop[2] * pole_pairs * 2)

    lamda_abc = np.array(lamda_abc, dtype=float)
    lamda_0 = float(np.mean(lamda_abc))  # (lamda_a + lamda_b + lamda_c) / 3

    # 1/8 대칭 모델 스케일링 적용 (8배)
    session.mo_groupselectblock(1)
    raw_torque = session.mo_blockintegral(22)
    torque = raw_torque * 8.0

    return lamda_abc, lamda_0, torque


def init_worker(base_fem_path):
    """각 워커 프로세스 시작 시 OS가 보장하는 빈 포트를 동적으로 할당받아 세션 초기화"""
    global _worker_session, _worker_fem_path

    name = mp.current_process().name
    try:
        worker_id = int(name.split('-')[-1]) - 1
    except Exception:
        worker_id = abs(hash(name)) % 1000

    port = find_free_port()
    _worker_fem_path = f"model_working_worker_{worker_id}_{port}.fem"

    max_retries = 3
    for attempt in range(max_retries):
        try:
            if os.path.exists(_worker_fem_path):
                os.remove(_worker_fem_path)
            shutil.copy(base_fem_path, _worker_fem_path)

            _worker_session = FemmSession(port=port, headless=HEADLESS_MODE)
            _worker_session.opendocument(_worker_fem_path)
            break
        except Exception as e:
            if attempt == max_retries - 1:
                raise RuntimeError(f"Worker {worker_id} (포트 {port}) 초기화 실패: {e}")
            time.sleep(1.0)


def worker_single_task(case_data):
    """개별 (I0, theta_e_deg) 케이스 연산 수행"""
    global _worker_session
    i0_val, theta_e_deg = case_data

    try:
        theta_mech_deg = theta_e_deg / pole_pairs
        lamda_abc, lamda_0, torque = run_femm_zero_seq(
            _worker_session, i0_val, theta_mech_deg
        )
        return (
            i0_val,
            theta_e_deg,
            lamda_0,
            lamda_abc[0],
            lamda_abc[1],
            lamda_abc[2],
            torque,
        ), None
    except Exception as e:
        return None, f"연산 중 오류 발생 (I0:{i0_val}, Theta:{theta_e_deg}): {e}"


def generate_zero_seq_flux_csv_multiprocessing():
    kill_lingering_femm()
    cleanup_working_files()

    base_fem_path = "ioniq5-14.FEM"
    if not os.path.exists(base_fem_path):
        raise FileNotFoundError(f"기준 모델 파일을 찾을 수 없습니다: {base_fem_path}")

    # 영상분 전류 I0: -350A ~ 350A (51점)
    i0_grid = np.linspace(-350.0, 350.0, 51)
    # 회전자 전기각: 필요에 따라 단일 각도(예: np.array([0.0]))로 변경 가능
    theta_e_grid = np.linspace(0.0, 360.0, 181)

    all_cases = []
    for theta_e_deg in theta_e_grid:
        for i0_val in i0_grid:
            all_cases.append((float(i0_val), float(theta_e_deg)))

    total_cases = len(all_cases)
    max_cores = mp.cpu_count()

    sys.stdout.write("==================================================\n")
    sys.stdout.write(" FEMM 영상분(0상분) 쇄교자속 LUT 생성\n")
    sys.stdout.write(f" - 최대 활용 코어 수: {max_cores} 개\n")
    sys.stdout.write(f" - 총 해석 케이스 수: {total_cases:,} 회\n")
    sys.stdout.write("==================================================\n")
    sys.stdout.flush()

    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"LUT_lamda0_{now}.csv"
    start_time = time.time()

    try:
        with open(output_file, mode="w", newline="", encoding="utf-8") as f_out:
            writer = csv.writer(f_out)
            writer.writerow([
                "I0_A",
                "theta_e_deg",
                "lamda_0_Wb",
                "lamda_a_Wb",
                "lamda_b_Wb",
                "lamda_c_Wb",
                "Torque",
            ])

            with Pool(
                processes=max_cores,
                initializer=init_worker,
                initargs=(base_fem_path,),
            ) as pool:
                with tqdm(total=total_cases, desc="영상분 LUT 생성 중", unit="case") as pbar:
                    for res, err in pool.imap_unordered(
                        worker_single_task, all_cases, chunksize=10
                    ):
                        if err is not None:
                            tqdm.write(f"[오류 발생]: {err}")
                            pbar.update(1)
                            continue

                        if res is not None:
                            writer.writerow([
                                res[0],
                                res[1],
                                f"{res[2]:.8f}",
                                f"{res[3]:.8f}",
                                f"{res[4]:.8f}",
                                f"{res[5]:.8f}",
                                f"{res[6]:.8f}",
                            ])
                            f_out.flush()

                        pbar.update(1)
    finally:
        kill_lingering_femm()
        cleanup_working_files()

    total_elapsed = time.time() - start_time
    t_hour = int(total_elapsed // 3600)
    t_min = int((total_elapsed % 3600) // 60)
    t_sec = int(total_elapsed % 60)

    sys.stdout.write("\n==================================================\n")
    sys.stdout.write(" [완료] 멀티프로세싱 영상분 쇄교자속 LUT 추출 성공!\n")
    sys.stdout.write(f" - 총 소요 시간: {t_hour}시간 {t_min}분 {t_sec}초 ({total_elapsed:.1f}초)\n")
    sys.stdout.write(f" - 파일 경로: {os.path.abspath(output_file)}\n")
    sys.stdout.write("==================================================\n")
    sys.stdout.flush()


if __name__ == '__main__':
    generate_zero_seq_flux_csv_multiprocessing()