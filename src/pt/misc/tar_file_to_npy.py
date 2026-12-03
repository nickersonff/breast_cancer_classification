import io
import tarfile
import numpy as np

def carregar_e_empilhar_npy(caminho_tar_gz):
    lista_de_arrays = []

    # 1. Abre o pacote .tar.gz diretamente
    with tarfile.open(caminho_tar_gz, "r:gz") as tar:
        # Filtra apenas arquivos .npy
        membros = [m for m in tar.getmembers() if m.isfile() and m.name.endswith('.npy')]
        # 2. Lê cada arquivo diretamente em memória
        for membro in membros:
            arquivo_bytes = tar.extractfile(membro).read()

            # Carrega o array NumPy a partir do buffer de memória (io.BytesIO)
            array_2d = np.load(io.BytesIO(arquivo_bytes))
            lista_de_arrays.append(array_2d)

    # 3. Empilha todos os arrays 2D (H, W) formando um único array 3D (N, H, W)
    array_3d = np.stack(lista_de_arrays, axis=0)
    return array_3d

if __name__ == "__main__":
    caminho_tar_gz = "C:\\Users\\Nickerson Ferreira\\Documents\\Projetos-Python\\breast_cancer_classification\\data\\cbis-ddsm\\npy\\npy_files_DDSM_crop.tar.gz"  # Substitua pelo caminho real
    array_3d_resultante = carregar_e_empilhar_npy(caminho_tar_gz)
    print(f"Array 3D resultante com forma: {array_3d_resultante.shape}")
    np.save("array_3d_resultante.npy", array_3d_resultante)
    