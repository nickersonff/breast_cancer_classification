import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------------------------------------------------
# 1. Função de Transformação da Imagem
# ---------------------------------------------------------
def transformar_imagem(img):
    """
    Insira aqui o tratamento para cada array carregado.
    """
    img_float = img.astype(np.float32)
    
    # Normalização min-max simples
    min_val, max_val = np.min(img_float), np.max(img_float)
    if max_val > min_val:
        img_norm = (img_float - min_val) / (max_val - min_val)
    else:
        img_norm = img_float
        
    # Exemplo: Inversão de contraste
    return 1.0 - img_norm

# ---------------------------------------------------------
# 2. Visualizador Interativo de Lista de Arquivos .npy
# ---------------------------------------------------------
class VisualizadorListaNPY:
    def __init__(self, origem_arquivos):
        """
        origem_arquivos: Pode ser o caminho de um diretório (str/Path) 
                         ou uma lista de caminhos de arquivos.
        """
        if isinstance(origem_arquivos, (str, Path)):
            pasta = Path(origem_arquivos)
            self.lista_arquivos = sorted(list(pasta.glob("*.npy")))
        else:
            self.lista_arquivos = [Path(p) for p in origem_arquivos]

        if not self.lista_arquivos:
            raise FileNotFoundError("Nenhum arquivo .npy foi encontrado na origem informada.")

        self.file_index = 0
        self.dados_atuais = None

        # Configura a janela do Matplotlib
        self.fig, self.ax = plt.subplots(figsize=(9, 7))
        self.fig.canvas.mpl_connect('key_press_event', self.ao_pressionar_tecla)

        # Carrega o primeiro arquivo e exibe
        self.carregar_arquivo_atual()
        self.atualizar_tela()

    def carregar_arquivo_atual(self):
        caminho_file = self.lista_arquivos[self.file_index]
        self.dados_atuais = np.load(caminho_file)

    def atualizar_tela(self):
        self.ax.clear()
        # Exibe a imagem
        self.ax.imshow(self.dados_atuais, cmap='gray')

        # Monta as informações de título
        nome_arquivo = self.lista_arquivos[self.file_index].name
        total_arquivos = len(self.lista_arquivos)

        titulo = (
            f"Arquivo [{self.file_index + 1}/{total_arquivos}]: {nome_arquivo}\n"
            f"Navegação: Arquivos [Seta Dir/Esq ou D/A] | Fatias [Seta Cima/Baixo ou W/S] | Sair [Q]"
        )
        self.ax.set_title(titulo, fontsize=10)
        self.ax.axis('off')

        self.fig.canvas.draw()

    def ao_pressionar_tecla(self, event):
        # --- Navegação Entre ARQUIVOS ---
        if event.key in ['right', 'd']:
            self.file_index = (self.file_index + 1) % len(self.lista_arquivos)
            self.carregar_arquivo_atual()
            self.atualizar_tela()
            
        elif event.key in ['left', 'a']:
            self.file_index = (self.file_index - 1) % len(self.lista_arquivos)
            self.carregar_arquivo_atual()
            self.atualizar_tela()

        # --- Fechar Janela ---
        elif event.key == 'q':
            plt.close(self.fig)

# ---------------------------------------------------------
# 3. Execução
# ---------------------------------------------------------
if __name__ == '__main__':
    # Opção A: Passar o caminho da pasta contendo os arquivos .npy
    caminho_pasta = "./data/vindr/npy"

    # Opção B: Passar uma lista manual de arquivos
    # caminho_pasta = ["arquivo1.npy", "dados/arquivo2.npy", "testes/imagem.npy"]

    app = VisualizadorListaNPY(caminho_pasta)
    plt.show()