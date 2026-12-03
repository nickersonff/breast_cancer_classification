import numpy as np
import cv2
import pydicom
import matplotlib.pyplot as plt

def gerar_mascara_mama(img: np.ndarray) -> np.ndarray:
    """
    Gera uma máscara binária (0 e 1) da mama utilizando limiarização de Otsu
    e mantém apenas o maior componente conectado (eliminando marcadores como 'R', 'L', 'MLO').
    """
    # Converte para 8-bit temporariamente para garantir compatibilidade com Otsu
    img_8u = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    _, thresh = cv2.threshold(img_8u, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Isola o maior objeto (tecido mamário) descartando ruídos/etiquetas no fundo
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    if num_labels > 1:
        maior_objeto = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mascara = (labels == maior_objeto).astype(np.uint8)
    else:
        mascara = (thresh > 0).astype(np.uint8)

    return mascara


def normalizar_minmax_mama(img: np.ndarray, mascara: np.ndarray = None) -> np.ndarray:
    """
    Normaliza a imagem para [0, 1] usando apenas o mínimo e máximo de dentro da mama.
    Valores menores que 0 (background) são zerados e a máscara é aplicada.
    """
    img_float = img.astype(np.float32)

    if mascara is None:
        mascara = gerar_mascara_mama(img_float)

    pixels_mama = img_float[mascara > 0]
    min_mama = np.min(pixels_mama)
    max_mama = np.max(pixels_mama)

    # Aplica a normalização na imagem inteira
    img_norm = (img_float - min_mama) / (max_mama - min_mama + 1e-8)

    # Tudo que for menor que 0 recebe 0 e zera o background via máscara
    img_norm = np.clip(img_norm, 0.0, 1.0)
    img_norm[mascara == 0] = 0.0

    return img_norm


def normalizar_zscore_mama(img: np.ndarray, mascara: np.ndarray = None) -> np.ndarray:
    """
    Aplica Z-score usando apenas a média e desvio padrão de dentro da mama.
    O background recebe o valor mínimo normalizado encontrado dentro da mama.
    """
    img_float = img.astype(np.float32)

    if mascara is None:
        mascara = gerar_mascara_mama(img_float)

    pixels_mama = img_float[mascara > 0]
    media_mama = np.mean(pixels_mama)
    std_mama = np.std(pixels_mama)

    # Aplica o Z-score na imagem inteira
    img_z = (img_float - media_mama) / (std_mama + 1e-8)

    # Calcula o menor valor dentro da mama após a transformação
    min_z_mama = np.min(img_z[mascara > 0])

    # Garante que o background (e valores menores que o mínimo da mama) receba min_z_mama
    img_z = np.maximum(img_z, min_z_mama)
    img_z[mascara == 0] = min_z_mama

    return img_z

def plotar_mascara_lado_a_lado(img: np.ndarray, mascara: np.ndarray):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 1. Imagem Original
    axes[0].imshow(img, cmap='gray')
    axes[0].set_title("Imagem Original")
    axes[0].axis('off')

    # 2. Máscara Binária (0 = preto, 1 = branco)
    axes[1].imshow(mascara, cmap='gray', vmin=0, vmax=1)
    axes[1].set_title("Máscara da Mama")
    axes[1].axis('off')

    # 3. Imagem com a Máscara Aplicada
    axes[2].imshow(img * mascara, cmap='gray')
    axes[2].set_title("Mama Segmentada")
    axes[2].axis('off')

    plt.tight_layout()
    plt.show()

def plotar_overlay_mama(img: np.ndarray, mascara: np.ndarray):
    # Normaliza a imagem base apenas para exibição
    img_vis = (img - img.min()) / (img.max() - img.min() + 1e-8)

    # Extrai o contorno da máscara para desenhar a linha de borda
    contornos, _ = cv2.findContours(mascara.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    plt.figure(figsize=(7, 7))
    
    # Plota a mamografia ao fundo
    plt.imshow(img_vis, cmap='gray')
    
    # Sobrepõe a máscara em vermelho semitransparente (alpha=0.25)
    # Usa np.ma.masked_where para deixar o background (0) totalmente transparente
    mascara_transparente = np.ma.masked_where(mascara == 0, mascara)
    plt.imshow(mascara_transparente, cmap='autumn', alpha=0.25)

    # Desenha a linha exata do contorno em ciano/amarelo
    for contorno in contornos:
        plt.plot(contorno[:, 0, 0], contorno[:, 0, 1], color='cyan', linewidth=1.5)

    plt.title("Sobreposição da Máscara e Contorno")
    plt.axis('off')
    plt.tight_layout()
    plt.show()

# ---------------------------------------------------------
# Exemplo de Uso
# ---------------------------------------------------------
if __name__ == "__main__":
    # Carrega a mamografia original (ex: uint16 ou float32)
    dicom_file = "data/vindr/51b47f9024ccad1356354f56ac916f29.dicom"
    ds = pydicom.dcmread(dicom_file)
    img_mamografia = ds.pixel_array.astype(np.float32)

    # Gera a máscara uma única vez para reaproveitar em ambas as normalizações
    mascara_mama = gerar_mascara_mama(img_mamografia)

    plotar_mascara_lado_a_lado(img_mamografia, mascara_mama)
    plotar_overlay_mama(img_mamografia, mascara_mama)

    # 1. Normalização Min-Max [0, 1] focada na mama
    img_minmax = normalizar_minmax_mama(img_mamografia, mascara=mascara_mama)

    # 2. Normalização Z-Score focada na mama
    img_zscore = normalizar_zscore_mama(img_mamografia, mascara=mascara_mama)

    print(f"Min-Max -> Min: {img_minmax.min():.4f} | Max: {img_minmax.max():.4f}")
    print(f"Z-Score -> Min (Background/Borda): {img_zscore.min():.4f} | Max: {img_zscore.max():.4f}")