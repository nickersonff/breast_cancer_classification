import numpy as np
import os
import matplotlib.pyplot as plt
from pt.utils.img_utils import *

def plot():
    # Mosaico 4 x 4 de imagens (16 imagens por página)
    inicio = 0
    linhas = 4
    colunas = 4
    quantidade = linhas * colunas  # 16 imagens por mosaico

    fim = min(inicio + quantidade, total_imagens)

    # Figura com proporção vertical adequada para as 16 mamografias
    fig, axes = plt.subplots(linhas, colunas, figsize=(18, 20))
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        idx = inicio + i
        if idx < fim:
            img = imagens[idx]
            img = (img - np.min(img))/ (np.max(img) - np.min(img))
            img *= 255
            img = np.array(img).astype(np.uint8)
            img, m = remove_annotation(img)
            ax.imshow(img, cmap="gray")
            ax.set_title(f"Índice {idx}\n{img.shape[0]}x{img.shape[1]}", fontsize=9)
        ax.axis("off")

    plt.suptitle(
        f"Mosaico 4x4 — Imagens de Índice {inicio} até {fim - 1}",
        fontsize=16,
        y=0.99,
    )
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Caminho do arquivo
    caminho_arquivo = "C:\\Users\\Nickerson Ferreira\\Documents\\Projetos-Python\\breast_cancer_classification\\array_3d_resultante-DDSM.npy"
    #caminho_tar_gz =  '/content/drive/MyDrive/npy_files_DDSM_crop.tar.gz'
    # 1. Leitura do arquivo com allow_pickle=True
    print(f"Carregando {caminho_arquivo} na memória...")
    imagens = np.load(caminho_arquivo, allow_pickle=True)
    #imagens = carregar_e_empilhar_npy(caminho_tar_gz)
    # 2. Levantamento das características do array
    total_imagens = len(imagens)
    tipo_var = type(imagens)
    tipo_array = imagens.dtype
    tipo_pixel = imagens[0].dtype

    # Resoluções e contagem total de pixels
    alturas = [img.shape[0] for img in imagens]
    larguras = [img.shape[1] for img in imagens]
    total_pixels = sum(img.size for img in imagens)
    tamanho_memoria_gb = sum(img.nbytes for img in imagens) / (1024 ** 3)
    tamanho_disco_gb = os.path.getsize(caminho_arquivo) / (1024 ** 3)

    print("=" * 65)
    print("         CARACTERÍSTICAS DE `imagens_processadas_ddsm.npy`")
    print("=" * 65)
    print(f"• Tipo da variável (Python)      : {tipo_var}")
    print(f"• Tipo do array principal        : {tipo_array}")
    print(f"• Tipo de dado dos pixels        : {tipo_pixel} ({imagens[0].itemsize} bytes por pixel)")
    print(f"• Total de imagens               : {total_imagens}")
    print(f"• Variação de Altura             : min {min(alturas)} px | max {max(alturas)} px (média {np.mean(alturas):.1f} px)")
    print(f"• Variação de Largura            : min {min(larguras)} px | max {max(larguras)} px (média {np.mean(larguras):.1f} px)")
    print(f"• Total acumulado de pixels      : {total_pixels:,} pixels")
    print(f"• Tamanho das imagens em RAM     : ~{tamanho_memoria_gb:.2f} GB")
    print(f"• Tamanho do arquivo em disco    : ~{tamanho_disco_gb:.2f} GB")
    print("=" * 65)

    plot()

    print(f"Calculando estatísticas globais sobre o conjunto total de {total_imagens} imagens...\n")

    global_min = float("inf")
    global_max = float("-inf")
    soma_total = 0.0
    total_zeros = 0
    tem_nan = False
    tem_inf = False

    # 1. Primeira passagem: Mínimo, Máximo, Soma total, Zeros e Integridade
    for i, img in enumerate(imagens):
        
        img = (img - np.min(img))/ (np.max(img) - np.min(img))

        img_min = float(img.min())
        img_max = float(img.max())

        if img_min < global_min:
            global_min = img_min
        if img_max > global_max:
            global_max = img_max

        soma_total += float(img.sum(dtype=np.float64))
        total_zeros += int(np.count_nonzero(img == 0))

        if not tem_nan and np.isnan(img).any():
            tem_nan = True
        if not tem_inf and np.isinf(img).any():
            tem_inf = True

    global_media = soma_total / total_pixels

    # 2. Segunda passagem: Desvio Padrão exato
    soma_diff_quad = 0.0
    for img in imagens:
        diff = img.astype(np.float64) - global_media
        soma_diff_quad += float(np.sum(diff * diff))

    global_std = np.sqrt(soma_diff_quad / total_pixels)
    pct_zeros = (total_zeros / total_pixels) * 100

    # Exibição dos resultados globais consolidados
    print("=" * 65)
    print("      ESTATÍSTICAS GLOBAIS CONSOLIDADAS (123 IMAGENS)")
    print("=" * 65)
    print(f"• Total acumulado de pixels     : {total_pixels:,}")
    print(f"• Valor Mínimo Global           : {global_min:.4f}")
    print(f"• Valor Máximo Global           : {global_max:.4f}")
    print(f"• Média Global                  : {global_media:.4f}")
    print(f"• Desvio Padrão Global          : {global_std:.4f}")
    print(f"• Contém NaNs no Conjunto?      : {'Sim' if tem_nan else 'Não'}")
    print(f"• Contém Infs no Conjunto?      : {'Sim' if tem_inf else 'Não'}")
    print(f"• Pixels com valor zero (fundo) : {total_zeros:,} ({pct_zeros:.2f}% do total)")
    print(f"• Pixels com sinal (> 0)        : {total_pixels - total_zeros:,} ({100 - pct_zeros:.2f}% do total)")
    print("=" * 65)
