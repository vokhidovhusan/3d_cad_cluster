import json
import shutil
import os
def copy_files_by_cluster(cluster_json_path, src_dir, out_dir, file_ext=".svg"):  # e.g. ".json", ".txt", ".png"
    
    # load cluster result
    with open(cluster_json_path, "r") as f:
        clusters = json.load(f)

    for cluster_id, ids in clusters.items():
        cluster_dir = os.path.join(out_dir, f"cluster_{cluster_id}")
        os.makedirs(cluster_dir, exist_ok=True)

        for file_id in ids:
            filename = file_id + file_ext
            src_path = os.path.join(src_dir, filename)
            dst_path = os.path.join(cluster_dir, filename)

            if os.path.exists(src_path):
                shutil.copy2(src_path, dst_path)
            else:
                print(f"⚠️ Missing file: {src_path}")
cluster_method = "cluster_dbscan.json"
cluster_json_path = f"results/DTS_pull_together/{cluster_method}"
src_dir = "datasets/separated_DTS_pull_together"
out_dir = "results/DTS_pull_together/clustered"
copy_files_by_cluster(cluster_json_path, src_dir, out_dir)