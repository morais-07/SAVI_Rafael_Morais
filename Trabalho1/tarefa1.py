#!/usr.bin/env python3

import open3d as o3d
import scipy
import numpy as np
import argparse
from scipy.optimize import minimize # Importar o otimizador correto
from copy import deepcopy

# ##################################################################
# --- INÍCIO: Funções de Otimização (Tarefa 3) ---
# ##################################################################

def objective_function(params):
    """
    Função Objetivo: Queremos minimizar o raio.
    Os 'params' são [xc, yc, zc, r].
    """
    radius = params[3]
    return radius

def constraint_function(params, all_points):
    """
    Função de Restrição: Todos os pontos devem estar dentro da esfera.
    A forma padrão do 'minimize' é C(x) >= 0.
    
    A nossa restrição é:
    r >= distancia(ponto, centro)
    ou
    r - distancia(ponto, centro) >= 0
    """
    # params = [xc, yc, zc, r]
    center = params[:3]
    radius = params[3]
    
    # Calcular distâncias de TODOS os pontos ao centro proposto
    # (points - center) usa broadcasting
    # np.linalg.norm(..., axis=1) calcula a distância euclidiana para cada ponto
    distances = np.linalg.norm(all_points - center, axis=1)
    
    # Retorna um array [r-d1, r-d2, ...]. 
    # O otimizador vai forçar todos os elementos deste array a serem >= 0.
    return radius - distances

# ##################################################################
# --- FIM: Funções de Otimização (Tarefa 3) ---
# ##################################################################


def main():

    # NOTA: Confirma que este caminho está correto
    base_path = '/home/rafael-morais/Desktop/SAVI/SAVI_Rafael_Morais/Trabalho1/tum_dataset'

    # --- Início do Código de Pré-processamento (Reutilizado) ---
    filename_rgb1 = f'{base_path}/rgb/1.png'
    rgb1 = o3d.io.read_image(filename_rgb1)
    filename_depth1 = f'{base_path}/depth/1.png'
    depth1 = o3d.io.read_image(filename_depth1)
    filename_rgb2 = f'{base_path}/rgb/2.png'
    rgb2 = o3d.io.read_image(filename_rgb2)
    filename_depth2 = f'{base_path}/depth/2.png'
    depth2 = o3d.io.read_image(filename_depth2)

    rgbd1 = o3d.geometry.RGBDImage.create_from_tum_format(rgb1, depth1)
    rgbd2 = o3d.geometry.RGBDImage.create_from_tum_format(rgb2, depth2)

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
    
    # (Nota: As normais não são necessárias para esta tarefa, 
    #  mas mantemos o downsampling)
    
    # --- Fim do Código de Pré-processamento ---

    
    # #######################################################
    # --- INÍCIO DA EXECUÇÃO DA TAREFA 3 ---
    # #######################################################

    print("--- A iniciar Tarefa 3: Esfera Englobante Mínima ---")

    # 1. Combinar as duas nuvens de pontos num único array NumPy
    all_points_np = np.vstack((
        np.asarray(pcd1_ds.points),
        np.asarray(pcd2_ds.points)
    ))
    print(f"Número total de pontos para a otimização: {len(all_points_np)}")

    # 2. Criar um "chute" inicial (x0) para os parâmetros [xc, yc, zc, r]
    
    # Centro inicial = média de todos os pontos (centróide)
    initial_center = np.mean(all_points_np, axis=0)
    
    # Raio inicial = distância do centróide ao ponto mais longínquo
    distances_from_initial = np.linalg.norm(all_points_np - initial_center, axis=1)
    initial_radius = np.max(distances_from_initial)
    
    # x0 é o nosso vetor de parâmetros inicial
    x0 = np.concatenate((initial_center, [initial_radius]))

    print("\n--- Otimização (Chute Inicial) ---")
    print(f"Centro Inicial (xc, yc, zc): {x0[:3]}")
    print(f"Raio Inicial (r): {x0[3]:.4f}")

    # 3. Formatar as restrições para o 'scipy.optimize.minimize'
    # A 'fun' é a nossa função de restrição
    # 'type': 'ineq' significa "inequality", e força fun(x) >= 0
    # 'args': são os argumentos extra a passar à 'fun' (neste caso, os pontos)
    constraints = ({
        'type': 'ineq',
        'fun': constraint_function,
        'args': (all_points_np,) 
    })
    
    # 4. Adicionar limites (Bounds)
    # O raio 'r' NUNCA pode ser negativo.
    # Os centros (xc, yc, zc) podem ser qualquer coisa (None)
    bounds = [(None, None), (None, None), (None, None), (0.001, None)] # Raio >= 0.001

    # 5. Executar a Otimização
    # 'SLSQP' (Sequential Least Squares Programming) é um método que
    # lida bem com restrições de desigualdade ('ineq').
    print("\nA executar otimização 'SLSQP' (pode demorar um pouco)...")
    
    result = minimize(
        objective_function,  # Minimizar o raio
        x0,                  # Chute inicial
        method='SLSQP',
        args=(),             # Nenhum argumento extra para a func. objetivo
        constraints=constraints,
        bounds=bounds,
        options={'disp': True, 'ftol': 1e-6} # 'ftol' = tolerância
    )

    # 6. Análise dos Resultados
    print("\n--- Resultado da Otimização ---")
    if result.success:
        optimized_params = result.x
        optimized_center = optimized_params[:3]
        optimized_radius = optimized_params[3]
        
        print(f"Otimização concluída com SUCESSO.")
        print(f"\nCentro da Esfera (xc, yc, zc): {optimized_center}")
        print(f"Raio da Esfera (r): {optimized_radius:.4f}")

        # Comparar com o inicial
        print(f"\nMelhoria do Raio: {initial_radius:.4f} (inicial) -> {optimized_radius:.4f} (final)")

        # 7. Visualização
        # Criar uma 'mesh' de esfera do Open3D
        sphere_mesh = o3d.geometry.TriangleMesh.create_sphere(radius=optimized_radius)
        
        # Mover a esfera para o centro otimizado
        sphere_mesh.translate(optimized_center)
        
        # Pintar as nuvens e a esfera
        pcd1_ds.paint_uniform_color([1, 0, 0]) # Vermelho
        pcd2_ds.paint_uniform_color([0, 0, 1]) # Azul
        sphere_mesh.paint_uniform_color([0.1, 0.8, 0.1]) # Verde
        
        # Fazer a esfera meio transparente (requer o Visualizer)
        sphere_mesh.compute_vertex_normals()
        
        # #######################################################
        # --- (NOVO) BLOCO DE VISUALIZAÇÃO COM TRANSPARÊNCIA ---
        # #######################################################
        
        print("\nA mostrar nuvens de pontos e a esfera englobante mínima (com transparência).")

        # 1. Definir o "material" da esfera para ser transparente
        # O 'base_color' tem 4 valores: R, G, B, Alpha (transparência)
        mat = o3d.visualization.rendering.MaterialRecord()
        mat.shader = "defaultLitTransparency" # Shader que suporta transparência
        mat.base_color = [0.1, 0.8, 0.1, 0.5] # 50% transparente (0.5)
        mat.base_roughness = 0.7
        mat.base_reflectance = 0.3

        # 2. Chamar a nova função de visualização 'draw()'
        # Passamos uma lista de dicionários, um para cada objeto
        o3d.visualization.draw(
            [
                # Dicionário para a nuvem vermelha
                {"name": "pcd1_source", "geometry": pcd1_ds},
                
                # Dicionário para a nuvem azul
                {"name": "pcd2_target", "geometry": pcd2_ds},
                
                # Dicionário para a esfera (com o material transparente)
                {"name": "esfera_minima", "geometry": sphere_mesh, "material": mat}
            ],
            show_skybox=False,  # Desligar o "céu" de fundo
            show_ui=True # Mostrar o menu de opções
        )
        
        # #######################################################
        # --- FIM DO NOVO BLOCO ---
        # #######################################################

    else:
        print(f"Otimização FALHOU. Mensagem: {result.message}")

    # #######################################################
    # --- FIM DA EXECUÇÃO DA TAREFA 3 ---
    # #######################################################


if __name__ == '__main__':
    main()