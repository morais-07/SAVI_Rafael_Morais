#!/usr/bin/env python3

import open3d as o3d
# import cv2 as cv 
from scipy.optimize import least_squares 
import scipy
import numpy as np
import matplotlib
import argparse
from copy import deepcopy 
import time # <--- ADICIONADO PARA A VISUALIZAÇÃO

# ##################################################################
# --- INÍCIO: Funções Auxiliares para a Tarefa 2 ---
# ##################################################################

def params_to_matrix(params):
    """
    Converte um vetor de 6 parâmetros [rx, ry, rz, tx, ty, tz] 
    numa matriz de transformação 4x4.
    """
    T = np.identity(4)
    R = o3d.geometry.get_rotation_matrix_from_xyz(params[:3])
    T[:3, :3] = R
    T[:3, 3] = params[3:]
    return T

def calculate_residuals(params, source_pts, target_pts, target_normals):
    """
    Calcula os residuais Point-to-Plane...
    """
    R = o3d.geometry.get_rotation_matrix_from_xyz(params[:3])
    t = params[3:]
    source_transformed = (R @ source_pts.T).T + t
    diff = source_transformed - target_pts
    residuals = np.sum(diff * target_normals, axis=1)
    return residuals

# ##################################################################
# --- (MODIFICADO) Função custom_icp ---
# ##################################################################

def custom_icp(source, target, initial_transformation, max_iterations=500, 
               tolerance=1e-7, max_correspondence_distance=0.1, 
               visualize=False): # <--- ADICIONADO NOVO PARÂMETRO
    """
    Executa o algoritmo ICP personalizado usando least_squares (Point-to-Plane).
    """
    print(f"A iniciar ICP personalizado... Iterações={max_iterations}, Tolerância={tolerance}")
    
    T_cumulative = deepcopy(initial_transformation) 
    
    # --- Configuração do Visualizador (Novo) ---
    vis = None
    source_vis = None
    if visualize:
        vis = o3d.visualization.Visualizer()
        vis.create_window(window_name='Progresso do ICP Iteração-a-Iteração')
        
        # Criar a geometria 'source' que vamos ATUALIZAR
        source_vis = deepcopy(source)
        source_vis.transform(initial_transformation) # Começa na posição inicial
        
        # Adicionar as geometrias à janela
        vis.add_geometry(source_vis)
        vis.add_geometry(target) # A 'target' (azul) nunca se move
    # --- Fim da Configuração do Visualizador ---
    
    kdtree = o3d.geometry.KDTreeFlann(target)
    source_pts_np = np.asarray(source.points)
    target_pts_np = np.asarray(target.points)
    target_normals_np = np.asarray(target.normals)
    
    prev_error = np.inf

    for i in range(max_iterations):
        
        # 2. Transformar pontos...
        source_current_pts_np = (T_cumulative[:3, :3] @ source_pts_np.T).T + T_cumulative[:3, 3]

        # 3. Encontrar Correspondências...
        source_indices = []
        target_indices = []
        for idx_s, pt_s in enumerate(source_current_pts_np):
            [k, idx_t, dist_sq] = kdtree.search_knn_vector_3d(pt_s, 1)
            if dist_sq[0] < max_correspondence_distance**2:
                source_indices.append(idx_s)
                target_indices.append(idx_t[0])

        if len(source_indices) < 10: 
            print("ICP falhou: Poucas correspondências.")
            break
        
        # 4. Preparar dados...
        current_source_to_align = source_current_pts_np[source_indices]
        target_corr_pts = target_pts_np[target_indices]
        target_corr_normals = target_normals_np[target_indices]

        # 5. Otimização...
        initial_guess_params = np.zeros(6) 
        result = least_squares(
            calculate_residuals,         
            initial_guess_params,        
            args=(current_source_to_align, target_corr_pts, target_corr_normals)
        )
        
        # 6. Aplicar Transformação
        optimal_params = result.x
        T_inc = params_to_matrix(optimal_params) # Esta é a transformação INCREMENTAL
        T_cumulative = T_inc @ T_cumulative
        
        # 7. Critério de Paragem...
        current_error = np.mean(result.fun**2) 
        print(f"Iter {i+1:02d}: MSE = {current_error:.8f}, N. Corresp. = {len(source_indices)}")

        # --- Atualização do Visualizador (Novo) ---
        if visualize:
            # Aplicamos apenas o *incremento* à nuvem que está a ser mostrada
            source_vis.transform(T_inc)
            
            vis.update_geometry(source_vis) # Diz ao Open3D que a 'source' mudou
            vis.poll_events()               # Processa eventos (ex: fechar janela)
            vis.update_renderer()           # Redesenha o ecrã
            time.sleep(0.1) # Pausa pequena (20ms) para ser visível
        # --- Fim da Atualização do Visualizador ---

        if np.abs(prev_error - current_error) < tolerance or current_error < tolerance:
            print("Convergência atingida.")
            break
        
        prev_error = current_error
        
    # --- Limpeza do Visualizador (Novo) ---
    if visualize:
        vis.destroy_window() # Fecha a janela quando o ICP terminar
    # --- Fim da Limpeza ---

    return T_cumulative

# ##################################################################
# --- FIM: Funções Auxiliares para a Tarefa 2 ---
# ##################################################################


def main():

    # NOTA: Confirma que este caminho está correto para o teu PC
    base_path = '/home/rafael-morais/Desktop/SAVI/SAVI_Rafael_Morais/Trabalho1/tum_dataset'

    # (Todo o teu código de carregamento e pré-processamento...
    #  ... permanece exatamente igual)
    filename_rgb1 = f'{base_path}/rgb/1.png'
    rgb1 = o3d.io.read_image(filename_rgb1)
    filename_depth1 = f'{base_path}/depth/1.png'
    depth1 = o3d.io.read_image(filename_depth1)
    filename_rgb2 = f'{base_path}/rgb/2.png'
    rgb2 = o3d.io.read_image(filename_rgb2)
    filename_depth2 = f'{base_path}/depth/2.png'
    depth2 = o3d.io.read_image(filename_depth2)
    rgbd1 = o3d.geometry.RGBDImage.create_from_tum_format(rgb1, depth1)
    rgbd2= o3d.geometry.RGBDImage.create_from_tum_format(rgb2, depth2)
    pcd1 = o3d.geometry.PointCloud.create_from_rgbd_image(
        rgbd1, o3d.camera.PinholeCameraIntrinsic(
            o3d.camera.PinholeCameraIntrinsicParameters.PrimeSenseDefault))
    pcd2 = o3d.geometry.PointCloud.create_from_rgbd_image(
        rgbd2, o3d.camera.PinholeCameraIntrinsic(
            o3d.camera.PinholeCameraIntrinsicParameters.PrimeSenseDefault))
    pcd1.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    pcd2.transform([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0], [0, 0, 0, 1]])
    voxel_size = 0.05
    pcd1_ds = pcd1.voxel_down_sample(voxel_size)
    pcd2_ds = pcd2.voxel_down_sample(voxel_size)
    print(f"Número de pontos em pcd1 (depois do downsampling): {len(pcd1_ds.points)}")
    r = voxel_size * 2.5
    m = 50
    pcd1_ds.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
    radius=r, max_nn=m))
    pcd2_ds.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
    radius=r, max_nn=m))
    pcd1_ds.orient_normals_consistent_tangent_plane(50)
    pcd2_ds.orient_normals_consistent_tangent_plane(50)
    # --- FIM DO PRÉ-PROCESSAMENTO ---
    
    # #######################################################
    # --- INÍCIO DA EXECUÇÃO DA TAREFA 2 ---
    # #######################################################

    source = pcd1_ds
    target = pcd2_ds
    
    source.paint_uniform_color([1, 0, 0])  # Vermelho (Source)
    target.paint_uniform_color([0, 0, 1])  # Azul (Target)
    axes_mesh = o3d.geometry.TriangleMesh().create_coordinate_frame(size=0.5)

    T_manual = np.identity(4)
    print("--- Transformação Inicial Manual (Exemplo) ---")
    print(T_manual)
    print("------------------------------------------------")

    # Visualizar o alinhamento inicial (Esta janela bloqueia, o que é bom)
    # Vês o "Antes", fechas, e depois o ICP começa.
    source_initial = deepcopy(source)
    source_initial.transform(T_manual)
    print("A mostrar alinhamento inicial MANUAL. Feche para iniciar o ICP.")
    o3d.visualization.draw_geometries([source_initial, target, axes_mesh])

    # 3. Executar o ICP Personalizado
    max_corr_dist = voxel_size * 3 
    
    final_transformation = custom_icp(
        source, 
        target, 
        T_manual,
        max_iterations=70,
        tolerance=1e-8, 
        max_correspondence_distance=max_corr_dist,
        visualize=True # <--- LIGAR A VISUALIZAÇÃO
    )
    
    print("\n--- Transformação Final (Custom ICP) ---")
    print(final_transformation)
    print("------------------------------------------")

    # 4. Visualização Final (Esta janela bloqueia, o que é bom)
    # Vês o "Depois" (resultado final estático)
    source_final = deepcopy(source)
    source_final.transform(final_transformation)
    
    print("A mostrar resultado final do ICP Personalizado.")
    o3d.visualization.draw_geometries([source_final, target, axes_mesh])
    
    # #######################################################
    # --- FIM DA EXECUÇÃO DA TAREFA 2 ---
    # #######################################################


if __name__== '__main__':
    main()

    