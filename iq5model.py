import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator

# 모터 기본 파라미터 설정
#poles = 8
#pole_pairs = poles / 2   # 극쌍수 (4)
#Rs = 0.0618             # 고정자 권선 저항 [Ω]
#J = 0.036

class iq5model:
    def __init__(self, pole=8, Rs=0.0618, Inertia = 0.036, lut="" , lut_zero=""):
        self.pole = pole
        self.pole_pairs = pole / 2.0
        self.Rs = Rs
        self.Inertia = Inertia
        self.interp_a = None
        self.interp_b = None
        self.interp_c = None
        self.interp_T = None
        self.interp_0_a = None
        self.interp_0_b = None  
        self.interp_0_c = None
        if lut:
            try:
                self.interp_a, self.interp_b, self.interp_c, self.interp_T = (
                    self.load_lut_abc_interpolators(lut)
                )
            except FileNotFoundError:
                print(f"[경고] LUT 파일을 찾을 수 없습니다: {lut}")
        else:
            print("[정보] LUT 파일 경로가 지정되지 않았습니다.")
        
        if lut_zero:
            try:
                self.interp_0_a, self.interp_0_b, self.interp_0_c = (
                    self.load_lut_abc_interpolators_zero(lut_zero)
                )
            except FileNotFoundError:
                print(f"[경고] LUT 파일을 찾을 수 없습니다: {lut_zero}")
        else:
            print("[정보] zero LUT 파일 경로가 지정되지 않았습니다.")

    def dq_to_abc(self, dq0, b):
        """dq0 -> abc 역변환 (b: 전기각 [rad])"""
        sr32 = np.sqrt(3) / 2
        clac2 = np.array([
            [1, -1/2, -1/2],
            [0, sr32, -sr32],
            [1, 1, 1] #<- [1/2, 1/2, 1/2] 1/2에서 1로 변경해야 정확히 일치
        ])
        cb = np.cos(b)
        sb = np.sin(b)
        park_3x3 = np.array([
            [cb, sb, 0],
            [-sb, cb, 0],
            [0, 0, 1]
        ])
        abc = clac2.T @ park_3x3.T @ dq0
        return abc
    def abc_to_dq(self,val_abc, b):
        """abc -> dq0 변환 (b: 전기각 [rad])"""
        sr32 = np.sqrt(3) / 2
        clac_3x3 = (2 / 3) * np.array([
            [1, -1/2, -1/2],
            [0, sr32, -sr32],
            [1/2, 1/2, 1/2]
        ])
        cb = np.cos(b)
        sb = np.sin(b)
        park_3x3 = np.array([
            [cb, sb, 0],
            [-sb, cb, 0],
            [0, 0, 1]
        ])
        dq0 = park_3x3 @ clac_3x3 @ val_abc
        return dq0
    def check_degree(self, degree):
        degree %= 360.0
        if degree < 0.0:
            degree += 360.0
        return np.radians(degree), degree

    def load_lut_abc_interpolators(self, lut):
        print("[정보] 3상(ABC) 쇄교자속 LUT CSV 파일 로딩 및 보간기 생성 중...")
        start_t = time.time()
        df_a = pd.read_csv(lut)
    
        pivot_df_a = df_a.pivot_table(
            index=['Id_A', 'Iq_A'], 
            columns='theta_e_deg', 
            values='lamda_a_Wb'
        )
        pivot_df_b = df_a.pivot_table(
            index=['Id_A', 'Iq_A'], 
            columns='theta_e_deg', 
            values='lamda_b_Wb'
        )
        pivot_df_c = df_a.pivot_table(
            index=['Id_A', 'Iq_A'], 
            columns='theta_e_deg', 
            values='lamda_c_Wb'
        )
        pivot_df_T = df_a.pivot_table(
                index=['Id_A', 'Iq_A'], 
                columns='theta_e_deg', 
                values='Torque'
        )

        # 피벗 테이블로부터 축(Axis) 값과 매트릭스 추출
        id_axis = pivot_df_a.index.get_level_values('Id_A').unique().values 
        iq_axis = pivot_df_a.index.get_level_values('Iq_A').unique().values  
        theta_axis = pivot_df_a.columns.values                                 
        
        matrix_3d_a = pivot_df_a.values.reshape(len(id_axis), len(iq_axis), len(theta_axis))
        matrix_3d_b = pivot_df_b.values.reshape(len(id_axis), len(iq_axis), len(theta_axis))
        matrix_3d_c = pivot_df_c.values.reshape(len(id_axis), len(iq_axis), len(theta_axis))
        matrix_3d_T = pivot_df_T.values.reshape(len(id_axis), len(iq_axis), len(theta_axis))
        # 범위 이탈 방지를 위한 bounds_error=False, fill_value=None 설정
        interpa = RegularGridInterpolator((id_axis, iq_axis, theta_axis), matrix_3d_a, method="cubic", bounds_error=False, fill_value=None)
        interpb = RegularGridInterpolator((id_axis, iq_axis, theta_axis), matrix_3d_b, method="cubic", bounds_error=False, fill_value=None)
        interpc = RegularGridInterpolator((id_axis, iq_axis, theta_axis), matrix_3d_c, method="cubic", bounds_error=False, fill_value=None)
        interpT = RegularGridInterpolator((id_axis, iq_axis, theta_axis), matrix_3d_T, method="cubic", bounds_error=False, fill_value=None)



        print(f"[완료] ABC 보간기 생성 완료 (소요 시간: {time.time() - start_t:.2f}초)")
        return interpa, interpb, interpc, interpT

    def load_lut_abc_interpolators_zero(self, lut_zero):
        print("[정보] 3상(ABC) 쇄교자속 LUT CSV 파일 로딩 및 보간기 생성 중...")
        start_t = time.time()
        df0 = pd.read_csv(lut_zero)
    
        pivot_df_a = df0.pivot_table(
            index=['I0_A'], 
            columns='theta_e_deg', 
            values='lamda_a_Wb'
        )
        pivot_df_b = df0.pivot_table(
            index=['I0_A'], 
            columns='theta_e_deg', 
            values='lamda_b_Wb'
        )
        pivot_df_c = df0.pivot_table(
            index=['I0_A'], 
            columns='theta_e_deg', 
            values='lamda_c_Wb'
        )


        # 피벗 테이블로부터 축(Axis) 값과 매트릭스 추출
        i0_axis = pivot_df_a.index.get_level_values('I0_A').unique().values 
        theta_axis = pivot_df_a.columns.values                                 
        
        matrix_2d_a = pivot_df_a.values.reshape(len(i0_axis), len(theta_axis))
        matrix_2d_b = pivot_df_b.values.reshape(len(i0_axis), len(theta_axis))
        matrix_2d_c = pivot_df_c.values.reshape(len(i0_axis), len(theta_axis))
        
        # 범위 이탈 방지를 위한 bounds_error=False, fill_value=None 설정
        interp0_a = RegularGridInterpolator((i0_axis, theta_axis), matrix_2d_a, method="cubic", bounds_error=False, fill_value=None)
        interp0_b = RegularGridInterpolator((i0_axis, theta_axis), matrix_2d_b, method="cubic", bounds_error=False, fill_value=None)
        interp0_c = RegularGridInterpolator((i0_axis, theta_axis), matrix_2d_c, method="cubic", bounds_error=False, fill_value=None)

        print(f"[완료] zero ABC 보간기 생성 완료 (소요 시간: {time.time() - start_t:.2f}초)")
        return interp0_a, interp0_b, interp0_c
    
    def get_lambda(self, skew=0, idq0=None, theta_elec_deg=None):
        id_val = idq0[0]
        iq_val = idq0[1]
        i0_val = idq0[2]

        theta_elec_rad, theta_elec_deg = self.check_degree(theta_elec_deg)

        if skew != 0:
            return self.get_lambda_skew(skew, id_val, iq_val, i0_val, theta_elec_deg)

        query_point0 = np.array([[0, 0, theta_elec_deg]])
        lamda_abc_0 = np.array([self.interp_a(query_point0)[0], self.interp_b(query_point0)[0], self.interp_c(query_point0)[0]])
        lamda_dq0_0 = self.abc_to_dq(lamda_abc_0, theta_elec_rad)
        
        #현재 쇄교자속 조회
        query_point = np.array([[id_val, iq_val, theta_elec_deg]])
        lamda_abc = np.array([self.interp_a(query_point)[0], self.interp_b(query_point)[0], self.interp_c(query_point)[0]])
        lamda_dq0 = self.abc_to_dq(lamda_abc, theta_elec_rad)
    
        #전류 스텝
        current_step = 1 #A
        #Ld 계산
        query_point_id1 = np.array([[id_val - current_step, iq_val, theta_elec_deg]])
        query_point_id2 = np.array([[id_val + current_step, iq_val, theta_elec_deg]])
        lamda_abc_id1 = np.array([self.interp_a(query_point_id1)[0], self.interp_b(query_point_id1)[0], self.interp_c(query_point_id1)[0]])
        lamda_abc_id2 = np.array([self.interp_a(query_point_id2)[0], self.interp_b(query_point_id2)[0], self.interp_c(query_point_id2)[0]])
        #lamda_dq0_id1 = self.abc_to_dq(lamda_abc_id1, theta_elec_rad)-lamda_dq0_0
        #lamda_dq0_id2 = self.abc_to_dq(lamda_abc_id2, theta_elec_rad)-lamda_dq0_0
        lamda_dq0_id1 = self.abc_to_dq(lamda_abc_id1, theta_elec_rad)
        lamda_dq0_id2 = self.abc_to_dq(lamda_abc_id2, theta_elec_rad)
    
        
        Ld = (lamda_dq0_id2 - lamda_dq0_id1)/(2*current_step)
        
    
        #Lq 계산
        query_point_iq1 = np.array([[id_val, iq_val - current_step, theta_elec_deg]])
        query_point_iq2 = np.array([[id_val, iq_val + current_step, theta_elec_deg]])
        lamda_abc_iq1 = np.array([self.interp_a(query_point_iq1)[0], self.interp_b(query_point_iq1)[0], self.interp_c(query_point_iq1)[0]])
        lamda_abc_iq2 = np.array([self.interp_a(query_point_iq2)[0], self.interp_b(query_point_iq2)[0], self.interp_c(query_point_iq2)[0]])
        lamda_dq0_iq1 = self.abc_to_dq(lamda_abc_iq1, theta_elec_rad)
        lamda_dq0_iq2 = self.abc_to_dq(lamda_abc_iq2, theta_elec_rad)
    
        
        Lq = (lamda_dq0_iq2 - lamda_dq0_iq1)/(2*current_step)

        #L0 계산
        if self.interp_0_a is not None and self.interp_0_b is not None and self.interp_0_c is not None:
            query_point_i01 = np.array([[i0_val - current_step, theta_elec_deg]])
            query_point_i02 = np.array([[i0_val + current_step, theta_elec_deg]])
            lamda_abc_i01 = np.array([self.interp_0_a(query_point_i01)[0], self.interp_0_b(query_point_i01)[0], self.interp_0_c(query_point_i01)[0]])
            lamda_abc_i02 = np.array([self.interp_0_a(query_point_i02)[0], self.interp_0_b(query_point_i02)[0], self.interp_0_c(query_point_i02)[0]])
            lamda_dq0_i01 = self.abc_to_dq(lamda_abc_i01, theta_elec_rad)
            lamda_dq0_i02 = self.abc_to_dq(lamda_abc_i02, theta_elec_rad)
            L0 = (lamda_dq0_i02 - lamda_dq0_i01)/(2*current_step)
        else:
            L0 = np.zeros(3)


        Ldq = np.array([[Ld[0],Lq[0],0],[Ld[1],Lq[1],0],[Ld[2],Lq[2],0]])
        #print(f"Ldq: {Ldq}")

        #각도 변위
        degree_step = 1.0
        #감마 계산
        dth1_rad, dth1_deg = self.check_degree(theta_elec_deg - degree_step)
        dth2_rad, dth2_deg = self.check_degree(theta_elec_deg + degree_step)
        
        query_point_th1 = np.array([[id_val, iq_val, dth1_deg]])
        query_point_th2 = np.array([[id_val, iq_val, dth2_deg]])
        lamda_abc_th1 = np.array([self.interp_a(query_point_th1)[0], self.interp_b(query_point_th1)[0], self.interp_c(query_point_th1)[0]])
        lamda_abc_th2 = np.array([self.interp_a(query_point_th2)[0], self.interp_b(query_point_th2)[0], self.interp_c(query_point_th2)[0]])
        lamda_dq0_th1 = self.abc_to_dq(lamda_abc_th1, dth1_rad )
        lamda_dq0_th2 = self.abc_to_dq(lamda_abc_th2, dth2_rad ) 
        
        gamma_dq0 = (lamda_dq0_th2 - lamda_dq0_th1 ) / (2 * np.radians(degree_step))
    
        return lamda_abc, lamda_dq0_0, lamda_dq0, Ldq, gamma_dq0
    
    def get_lambda_skew(self, skew, id_val, iq_val, i0_val, theta_elec_deg):

        theta_elec_rad, theta_elec_deg = self.check_degree(theta_elec_deg)
        theta_elec_rad1, theta_elec_deg1 = self.check_degree(theta_elec_deg+0.5*skew)
        theta_elec_rad2, theta_elec_deg2 = self.check_degree(theta_elec_deg-0.5*skew)

        query_point1 = np.array([[0, 0, theta_elec_deg1]])
        query_point2 = np.array([[0, 0, theta_elec_deg2]])
        lamda_abc_1 = np.array([self.interp_a(query_point1)[0], self.interp_b(query_point1)[0], self.interp_c(query_point1)[0]])
        lamda_abc_2 = np.array([self.interp_a(query_point2)[0], self.interp_b(query_point2)[0], self.interp_c(query_point2)[0]])
        lamda_abc_0 = 0.5 * (lamda_abc_1 + lamda_abc_2)
        lamda_dq0_0 = self.abc_to_dq(lamda_abc_0, theta_elec_rad).copy()
        

        #현재 쇄교자속 조회
        query_point1 = np.array([[id_val, iq_val, theta_elec_deg1]])
        query_point2 = np.array([[id_val, iq_val, theta_elec_deg2]])
        lamda_abc1 = np.array([self.interp_a(query_point1)[0], self.interp_b(query_point1)[0], self.interp_c(query_point1)[0]])
        lamda_abc2 = np.array([self.interp_a(query_point2)[0], self.interp_b(query_point2)[0], self.interp_c(query_point2)[0]])
        lamda_abc = 0.5 * (lamda_abc1 + lamda_abc2)
        lamda_dq0 = self.abc_to_dq(lamda_abc, theta_elec_rad).copy()
    
        #전류 스텝
        current_step = 1 #A
        #Ld 계산
        query_point_id11 = np.array([[id_val - current_step, iq_val, theta_elec_deg1]])
        query_point_id12 = np.array([[id_val - current_step, iq_val, theta_elec_deg2]])
        query_point_id21 = np.array([[id_val + current_step, iq_val, theta_elec_deg1]])
        query_point_id22 = np.array([[id_val + current_step, iq_val, theta_elec_deg2]])
        lamda_abc_id11 = np.array([self.interp_a(query_point_id11)[0], self.interp_b(query_point_id11)[0], self.interp_c(query_point_id11)[0]])
        lamda_abc_id12 = np.array([self.interp_a(query_point_id12)[0], self.interp_b(query_point_id12)[0], self.interp_c(query_point_id12)[0]])
        lamda_abc_id21 = np.array([self.interp_a(query_point_id21)[0], self.interp_b(query_point_id21)[0], self.interp_c(query_point_id21)[0]])
        lamda_abc_id22 = np.array([self.interp_a(query_point_id22)[0], self.interp_b(query_point_id22)[0], self.interp_c(query_point_id22)[0]])
        lamda_abc_id1 = 0.5 * (lamda_abc_id11 + lamda_abc_id12)
        lamda_abc_id2 = 0.5 * (lamda_abc_id21 + lamda_abc_id22)
        lamda_dq0_id1 = self.abc_to_dq(lamda_abc_id1, theta_elec_rad)
        lamda_dq0_id2 = self.abc_to_dq(lamda_abc_id2, theta_elec_rad)
    
        
        Ld = (lamda_dq0_id2 - lamda_dq0_id1)/(2*current_step)
        
    
        #Lq 계산
        query_point_iq11 = np.array([[id_val, iq_val - current_step, theta_elec_deg1]])
        query_point_iq12 = np.array([[id_val, iq_val - current_step, theta_elec_deg2]])
        query_point_iq21 = np.array([[id_val, iq_val + current_step, theta_elec_deg1]])
        query_point_iq22 = np.array([[id_val, iq_val + current_step, theta_elec_deg2]])
        lamda_abc_iq11 = np.array([self.interp_a(query_point_iq11)[0], self.interp_b(query_point_iq11)[0], self.interp_c(query_point_iq11)[0]])
        lamda_abc_iq12 = np.array([self.interp_a(query_point_iq12)[0], self.interp_b(query_point_iq12)[0], self.interp_c(query_point_iq12)[0]])
        lamda_abc_iq21 = np.array([self.interp_a(query_point_iq21)[0], self.interp_b(query_point_iq21)[0], self.interp_c(query_point_iq21)[0]])
        lamda_abc_iq22 = np.array([self.interp_a(query_point_iq22)[0], self.interp_b(query_point_iq22)[0], self.interp_c(query_point_iq22)[0]])
        lamda_abc_iq1 = 0.5 * (lamda_abc_iq11 + lamda_abc_iq12)
        lamda_abc_iq2 = 0.5 * (lamda_abc_iq21 + lamda_abc_iq22)
        lamda_dq0_iq1 = self.abc_to_dq(lamda_abc_iq1, theta_elec_rad)
        lamda_dq0_iq2 = self.abc_to_dq(lamda_abc_iq2, theta_elec_rad)
    
        
        Lq = (lamda_dq0_iq2 - lamda_dq0_iq1)/(2*current_step)

        #L0 계산
        if self.interp_0_a is not None and self.interp_0_b is not None and self.interp_0_c is not None:
            query_point_i011 = np.array([[i0_val - current_step, theta_elec_deg1]])
            query_point_i012 = np.array([[i0_val - current_step, theta_elec_deg2]])
            query_point_i021 = np.array([[i0_val + current_step, theta_elec_deg1]])
            query_point_i022 = np.array([[i0_val + current_step, theta_elec_deg2]])
            lamda_abc_i011 = np.array([self.interp_0_a(query_point_i011)[0], self.interp_0_b(query_point_i011)[0], self.interp_0_c(query_point_i011)[0]])
            lamda_abc_i012 = np.array([self.interp_0_a(query_point_i012)[0], self.interp_0_b(query_point_i012)[0], self.interp_0_c(query_point_i012)[0]])
            lamda_abc_i021 = np.array([self.interp_0_a(query_point_i021)[0], self.interp_0_b(query_point_i021)[0], self.interp_0_c(query_point_i021)[0]])
            lamda_abc_i022 = np.array([self.interp_0_a(query_point_i022)[0], self.interp_0_b(query_point_i022)[0], self.interp_0_c(query_point_i022)[0]])
            lamda_abc_i01 = 0.5 * (lamda_abc_i011 + lamda_abc_i012)
            lamda_abc_i02 = 0.5 * (lamda_abc_i021 + lamda_abc_i022)
            lamda_dq0_i01 = self.abc_to_dq(lamda_abc_i01, theta_elec_rad)
            lamda_dq0_i02 = self.abc_to_dq(lamda_abc_i02, theta_elec_rad)
            L0 = (lamda_dq0_i02 - lamda_dq0_i01)/(2*current_step)
        else:
            L0 = np.zeros(3)


        Ldq = np.array([[Ld[0],Lq[0],0],[Ld[1],Lq[1],0],[Ld[2],Lq[2],0]])
        #print(f"Ldq: {Ldq}")

        #각도 변위
        degree_step = 1.0
        #감마 계산
        dth1_rad, _ = self.check_degree(theta_elec_deg - degree_step)
        dth2_rad, _ = self.check_degree(theta_elec_deg + degree_step)
        _, dth11_deg = self.check_degree(theta_elec_deg1 - degree_step)
        _, dth12_deg = self.check_degree(theta_elec_deg2 - degree_step)
        _, dth21_deg = self.check_degree(theta_elec_deg1 + degree_step)
        _, dth22_deg = self.check_degree(theta_elec_deg2 + degree_step)
        
        query_point_th11 = np.array([[id_val, iq_val, dth11_deg]])
        query_point_th12 = np.array([[id_val, iq_val, dth12_deg]])
        query_point_th21 = np.array([[id_val, iq_val, dth21_deg]])
        query_point_th22 = np.array([[id_val, iq_val, dth22_deg]])
        lamda_abc_th11 = np.array([self.interp_a(query_point_th11)[0], self.interp_b(query_point_th11)[0], self.interp_c(query_point_th11)[0]])
        lamda_abc_th12 = np.array([self.interp_a(query_point_th12)[0], self.interp_b(query_point_th12)[0], self.interp_c(query_point_th12)[0]])
        lamda_abc_th21 = np.array([self.interp_a(query_point_th21)[0], self.interp_b(query_point_th21)[0], self.interp_c(query_point_th21)[0]])
        lamda_abc_th22 = np.array([self.interp_a(query_point_th22)[0], self.interp_b(query_point_th22)[0], self.interp_c(query_point_th22)[0]])

        lamda_abc_th1 = 0.5 * (lamda_abc_th11 + lamda_abc_th12)
        lamda_abc_th2 = 0.5 * (lamda_abc_th21 + lamda_abc_th22)
        lamda_dq0_th1 = self.abc_to_dq(lamda_abc_th1, dth1_rad)
        lamda_dq0_th2 = self.abc_to_dq(lamda_abc_th2, dth2_rad)

        lamda_dq0_th11 = self.abc_to_dq(lamda_abc_th11, dth1_rad )
        lamda_dq0_th12 = self.abc_to_dq(lamda_abc_th12, dth1_rad )
        lamda_dq0_th21 = self.abc_to_dq(lamda_abc_th21, dth2_rad )
        lamda_dq0_th22 = self.abc_to_dq(lamda_abc_th22, dth2_rad )

        lamda_dq0_th1 = (0.5*lamda_dq0_th11 + 0.5*lamda_dq0_th12)/2
        lamda_dq0_th2 = (0.5*lamda_dq0_th21 + 0.5*lamda_dq0_th22)/2

        gamma_dq0 = (lamda_dq0_th2 - lamda_dq0_th1 ) / (2 * np.radians(degree_step))

        return lamda_abc, lamda_dq0_0, lamda_dq0, Ldq, gamma_dq0

    def state_space_matrix_A(self, skew=0, idq0=None, theta_elec_deg=None, we=None):
        """상태공간 행렬 계산"""
        lamda_abc, lamda_dq0_0, lamda_dq0, Ldq, gamma_dq0 =self.get_lambda(skew = skew, idq0=idq0, theta_elec_deg=theta_elec_deg)  # Ldq 계산을 위해 호출
        rd,rq,r0,pf = gamma_dq0[0], gamma_dq0[1], gamma_dq0[2], lamda_dq0_0[0]
        Ld, Lq, L0 = Ldq[0, 0], Ldq[1, 1], Ldq[2, 2]+1e-5
        
        A = np.zeros((3, 3))
        A[0, 0],A[0, 1],A[0, 2] = -self.Rs/Ld  , we*Lq/Ld     , 0
        A[1, 0],A[1, 1],A[1, 2] = -we*Ld/Lq    , -self.Rs/Lq  , 0
        A[2, 0],A[2, 1],A[2, 2] =  0           , 0            , -self.Rs/L0
        B = np.zeros((3, 3))
        B[0, 0],B[1, 1],B[2, 2] = 1/Ld, 1/Lq, 1/L0
        D = np.zeros((3, 1))
        D[0, 0],D[1, 0],D[2, 0] = rd/Ld, (pf + rq)/Lq, r0/L0
        return A, B, -we*D
    
if __name__ == "__main__":
    iq5 = iq5model(Rs=0.0618,lut="./LUT_lamda_abcT_20261119_091223.csv", lut_zero="./LUT_lamda0_20261215_161132.csv")
    A,_,_ = iq5.state_space_matrix_A(skew=15,idq0=[10, -5, -5], theta_elec_deg=140, we=400/60*2*np.pi)
    eigval, eigvec = np.linalg.eig(A)
    print(f"Eigenvalues of A: {eigval}")



