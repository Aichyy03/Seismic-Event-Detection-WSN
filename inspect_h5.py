import h5py

path = "data/dataset_earthquakes/waveforms.hdf5"

with h5py.File(path, "r") as f:
    print("TOP LEVEL:")
    for key in f.keys():
        print(" -", key, "=>", type(f[key]))

    print("\nDATA GROUP KEYS:")
    data_group = f["data"]
    for key in data_group.keys():
        print(" -", key, "=>", type(data_group[key]))
