import os
from tkinter import Tk
from Files.Train import train_model_with_weights
from Files.Interfaces.UserInterface import ColorApp

def main():

    weight_sets = [
        [0.2, 1.5, 1.5],
        [0.1, 2.0, 2.0],
        [0.1, 3.0, 3.0],
        [0.3, 1.0, 1.0],
        [0.05, 4.0, 4.0],
    ]
    # for k in range (1,6):
    #     train_model_with_weights('../Data/PhotosColorPicker', '../Data/Res_ColorPickerCustomPicker', num_colors=k,weight_sets=weight_sets)

    # GUI uzytkownika
    root = Tk()
    app = ColorApp(root)
    root.mainloop()

if __name__ == '__main__':
    main()