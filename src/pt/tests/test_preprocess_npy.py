import glob

from pt.utils.constants import Constants
import pandas as pd
from pt.misc.preprocessed_files import batch_dicom_preprocess, random_n_samples, salvar_npy_como_jpg
import os

def run():
    type = "jpg" # npy ou jpg
    db = "vindr" # vindr ou cbis-ddsm

    config = Constants.get_config()

    if type == "npy":

        columns = {}

        save_path = ""
        if db == "cbis-ddsm":
            metadata_file = "data/metadata/cbis-ddsm/metadata_cbis_ddsm.csv"
            save_path = os.path.join(Constants.get_absolute_project_path(), "data/cbis-ddsm/npy/imagens_processadas-ddsm.npy")
            columns = {
                                'patient_id': str,
                                'image file path': str,
                                'assessment': int,
                                'image view': str,
                                'left or right breast': str,
                            }
        elif db == "vindr":
            columns = {
                        'study_id': str,
                        'image_id': str,
                        'manufacturer': str,
                        'breast_birads': int,
                    }
            metadata_file = "data/metadata/vindr/breast-level_annotations_manufactures.csv"
            save_path = os.path.join(Constants.get_absolute_project_path(), "data/vindr/npy/imagens_processadas-vindr.npy")

        metadata_file = os.path.join(Constants.get_absolute_project_path(), metadata_file)
        df = pd.read_csv(metadata_file, dtype=columns)
        manufacturers = config['dataset_config'].get('manufacturers', [])
        if (db == "vindr" and len(manufacturers) > 0):
            df = df[df['manufacturer'].isin(manufacturers)]

        df_1 = random_n_samples(df, n=30, birads=1, birads_column='breast_birads' if db == "vindr" else 'assessment')
        df_2 = random_n_samples(df, n=30, birads=2, birads_column='breast_birads' if db == "vindr" else 'assessment')
        df_3 = random_n_samples(df, n=30, birads=3, birads_column='breast_birads' if db == "vindr" else 'assessment')
        df_4 = random_n_samples(df, n=30, birads=4, birads_column='breast_birads' if db == "vindr" else 'assessment')
        df_5 = random_n_samples(df, n=30, birads=5, birads_column='breast_birads' if db == "vindr" else 'assessment')

        df = pd.concat([df_1, df_2, df_3, df_4, df_5], ignore_index=True)
        data_list = []
        for _, row in df.iterrows():
            if db == "cbis-ddsm":
                dicom_root = config['io_dirs'].get('dicom_root_DDSM')
                dir_name = row['image file path'].split('/')[0]
                dicom_file = glob.glob(os.path.join(dicom_root, dir_name, "**", "*.dcm"), recursive=True)
                dicom_file = dicom_file[0] if len(dicom_file) > 0 else None
                
            elif db == "vindr":    
                dicom_file = f"{row['study_id']}/{row['image_id']}.dicom"
                dicom_file = os.path.join(config['io_dirs'].get('dicom_root_VINDR'), dicom_file)
            
            data_list.append(dicom_file)

        batch_dicom_preprocess(data_list, save_path, norm='z-score', filter='CLAHE', size=1024, type_file="npy")
    
    elif type == "jpg":

        if db == "cbis-ddsm":
            save_path = os.path.join(Constants.get_absolute_project_path(), "data/cbis-ddsm/npy/imagens_processadas-ddsm.npy")
            pasta_saida = os.path.join(Constants.get_absolute_project_path(), "data/cbis-ddsm/jpg/")
        elif db == "vindr":
            save_path = os.path.join(Constants.get_absolute_project_path(), "data/vindr/npy/imagens_processadas-vindr.npy")
            pasta_saida = os.path.join(Constants.get_absolute_project_path(), "data/vindr/jpg/")
        
        salvar_npy_como_jpg(save_path, pasta_saida)


if __name__ == "__main__":
    run()
    
    
        