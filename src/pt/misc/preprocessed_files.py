import os
import cv2
import numpy as np
import pydicom
from pt.utils.img_utils import *
from scipy.signal import wiener
from sklearn import preprocessing
from pt.orchestrator import init_datalist_parser

def batch_dicom_preprocess(dicom_files, save_path, norm="", filter="", size=224, type_file=""):
    """
    Processa uma lista de arquivos DICOM e salva todos em um único arquivo .npy
    
    Args:
        dicom_files (list): Lista com os caminhos dos arquivos DICOM.
        save_path (str): Caminho completo (incluindo o nome do arquivo) onde o .npy será salvo.
        norm (str): Tipo de normalização ("z-score" ou "min-max").
        filter (str): Tipo de filtro a ser aplicado.
        size (int): Tamanho para redimensionamento (ex: 224).
    """
    processed_images = []
    
    for dicom_file in dicom_files:
        try:
            # Lê as tags e os pixels do DICOM
            ds = pydicom.dcmread(dicom_file)
            
            curr_img = ds.pixel_array.astype(np.float32)
            curr_img = crop(curr_img)

            if filter != "":
                curr_img = (curr_img - np.min(curr_img)) / (np.max(curr_img) - np.min(curr_img))
                curr_img *= 255

            if "MEDIAN" in filter:
                curr_img = cv2.medianBlur(np.array(curr_img, dtype=np.uint8), ksize=3)

            if "GAUSSIAN" in filter:
                curr_img = cv2.GaussianBlur(curr_img, ksize=(3,3), sigmaX=1, sigmaY=1)

            if "WIENER" in filter:
                curr_img = wiener(curr_img.astype(np.float32), (7, 7))
                
            if "BILATERAL" in filter:
                curr_img = np.array(curr_img, dtype=np.uint8)
                curr_img = cv2.bilateralFilter(curr_img, 5, 5 * 2, 5 / 2)
                
            if "CLAHE" in filter:
                curr_img = clahe(curr_img, size=32, clip=3.0)
                
            if norm == "z-score":
                img_flat = curr_img.flatten()
                norm_img = preprocessing.StandardScaler().fit_transform(img_flat.reshape(-1,1)).flatten()
                curr_img = norm_img.reshape(curr_img.shape)

            elif norm == "min-max":
                img_flat = curr_img.flatten()
                norm_img = preprocessing.MinMaxScaler().fit_transform(img_flat.reshape(-1,1)).flatten()
                curr_img = norm_img.reshape(curr_img.shape)
            
            # Redimensionamento
            if size is not None: 
                curr_img = cv2.resize(curr_img, (size, size))       

            # Adiciona a imagem processada à lista
            processed_images.append(curr_img.astype(np.float32))
            
        except BaseException as e:
            print(f"[WARNING] Reading {dicom_file} failed with Exception: {e}")

    # Verifica se há imagens processadas para salvar
    if len(processed_images) > 0:
        # Converte a lista de arrays em um único array NumPy com formato (N, Altura, Largura, Canais)
        #final_array = np.array(processed_images)
        final_array = np.array(processed_images, dtype=object)
        # Salva o arquivo .npy consolidado
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.save(save_path, final_array)
        print(f"Arquivo salvo com sucesso em {save_path}. Formato final do array: {final_array.shape}")
        return True
    else:
        print("Nenhuma imagem válida foi processada.")
        return False

def random_n_samples(df, n: 30, birads=1, birads_column='breast_birads'):
    
    df_filtrado = df[df[birads_column] == birads]
    print(f"Número de amostras disponíveis para BI-RADS {birads}: {len(df_filtrado)}")
    n_amostras = min(n, len(df_filtrado))
    amostra_aleatoria = df_filtrado.sample(n=n_amostras, random_state=42)

    return amostra_aleatoria


def salvar_npy_como_jpg(caminho_npy, pasta_saida):
    """
    Lê um arquivo .npy contendo múltiplas imagens e salva cada uma como .jpg
    
    Args:
        caminho_npy (str): Caminho para o arquivo .npy (ex: 'imagens_processadas.npy').
        pasta_saida (str): Diretório onde as imagens JPG serão salvas.
    """
    # 1. Carrega o arquivo .npy
    print(f"Carregando o arquivo {caminho_npy}...")
    imagens = np.load(caminho_npy, allow_pickle=True)
    
    print(f"Formato do array carregado: {imagens.shape}")
    # O formato esperado deve ser (150, altura, largura, canais) ou (150, altura, largura)
    
    # 2. Cria a pasta de saída se ela não existir
    os.makedirs(pasta_saida, exist_ok=True)
    
    # 3. Itera por cada imagem do array
    for i, img in enumerate(imagens):
        # Opcional: Se as imagens estiverem normalizadas em ponto flutuante entre [0.0, 1.0] ou [0, 255],
        # certifique-se de que estão no formato uint8 [0, 255] que o OpenCV espera para salvar.
        
        if img.dtype != np.uint8:
            # Se estiverem no intervalo [0, 1], multiplique por 255. 
            # Caso já estejam em outra escala, ajuste conforme necessário.
            img = (img - np.min(img))/ (np.max(img) - np.min(img))
            img *= 255
            img = np.clip(img, 0, 255).astype(np.uint8)
            
        # Define o caminho do arquivo JPG de destino
        nome_arquivo = os.path.join(pasta_saida, f"imagem_{i+1:03d}.jpg")
        
        # Salva a imagem usando OpenCV
        cv2.imwrite(nome_arquivo, img)
        
    print(f"Processo concluído! {len(imagens)} imagens foram salvas na pasta '{pasta_saida}'.")

# Exemplo de uso:
# salvar_npy_como_jpg("caminho/do/seu/arquivo.npy", "./imagens_jpg")
