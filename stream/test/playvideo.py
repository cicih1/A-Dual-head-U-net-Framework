import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, Text, filedialog
from PIL import Image, ImageTk


def load_frame_data(txt_file):
    """从 txt 文件加载 Frame、Angle、Class 数据"""
    frame_data = {}
    with open(txt_file, 'r') as file:
        lines = file.readlines()
        frame_id, angle, class_label = None, None, None
        for line in lines:
            line = line.strip()
            if line.startswith("Frame"):
                frame_id = int(line.split()[1][:-1])
            elif line.startswith("Angle"):
                angle = float(line.split()[1])
            elif line.startswith("Class"):
                class_label = line.split()[1]
                if frame_id is not None:
                    frame_data[frame_id] = (angle, class_label)
    return frame_data


def select_video():
    global video_path
    video_path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4;*.avi")])
    if video_path:
        path_text.delete(1.0, tk.END)
        path_text.insert(tk.END, f"Video Path: {video_path}\n")


def select_txt():
    global txt_path
    txt_path = filedialog.askopenfilename(filetypes=[("Text Files", "*.txt")])
    if txt_path:
        path_text.delete(1.0, tk.END)
        path_text.insert(tk.END, f"Video Path: {video_path}\nData File Path: {txt_path}\n")


def play_video_with_overlay():
    global video_path, txt_path
    if not video_path or not txt_path:
        path_text.delete(1.0, tk.END)
        path_text.insert(tk.END, "Please select video and data file first!")
        return

    cap = cv2.VideoCapture(video_path)
    frame_data = load_frame_data(txt_path)

    if not cap.isOpened():
        path_text.delete(1.0, tk.END)
        path_text.insert(tk.END, "Can not open the video")
        return

    def update_frame():
        ret, frame = cap.read()
        if not ret:
            cap.release()
            return

        frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        angle, class_label = frame_data.get(frame_id, ("N/A", "N/A"))

        # 更新信息显示
        angle_text.delete(1.0, tk.END)
        angle_text.insert(tk.END, f"{angle:.2f}" if isinstance(angle, float) else angle)

        state_text.delete(1.0, tk.END)
        state_text.insert(tk.END, class_label)

        # 更新视频帧
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = Image.fromarray(frame)
        # 调整图像大小以适应显示
        display_width = 400  # 设置显示宽度
        ratio = display_width / frame.width
        display_height = int(frame.height * ratio)
        frame = frame.resize((display_width, display_height), Image.Resampling.LANCZOS)

        frame = ImageTk.PhotoImage(frame)
        video_label.config(image=frame)
        video_label.image = frame

        root.after(25, update_frame)

    update_frame()


# 创建主窗口
root = tk.Tk()
root.title("Pose State Perception System")

# 创建主框架
main_frame = ttk.Frame(root, padding="10")
main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

# 创建路径显示区域
path_frame = ttk.LabelFrame(main_frame, text="File Path", padding="5")
path_frame.grid(row=0, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)

path_text = Text(path_frame, height=2, width=60)
path_text.grid(row=0, column=0, sticky=(tk.W, tk.E))

# 创建按钮区域
button_frame = ttk.Frame(main_frame)
button_frame.grid(row=1, column=0, columnspan=3, pady=5)

ttk.Button(button_frame, text="Select Video", command=select_video).grid(row=0, column=0, padx=5)
ttk.Button(button_frame, text="Select Data File", command=select_txt).grid(row=0, column=1, padx=5)
ttk.Button(button_frame, text="Play Video", command=play_video_with_overlay).grid(row=0, column=2, padx=5)

# 创建视频显示区域
video_label = ttk.Label(main_frame)
video_label.grid(row=2, column=0, columnspan=3, pady=5)

# 创建信息显示区域
info_frame = ttk.Frame(main_frame)
info_frame.grid(row=3, column=0, columnspan=3, pady=5)

# Angle显示
angle_label_frame = ttk.LabelFrame(info_frame, text="Angle(degree)", padding="5")
angle_label_frame.grid(row=0, column=0, padx=5)
angle_text = Text(angle_label_frame, height=1, width=15)
angle_text.grid(row=0, column=0)

# State显示
state_label_frame = ttk.LabelFrame(info_frame, text="Pose State", padding="5")
state_label_frame.grid(row=0, column=1, padx=5)
state_text = Text(state_label_frame, height=1, width=15)
state_text.grid(row=0, column=0)

# 配置网格权重
root.columnconfigure(0, weight=1)
root.rowconfigure(0, weight=1)
main_frame.columnconfigure(1, weight=1)

# 初始化变量
video_path = ""
txt_path = ""

# 启动主循环
root.mainloop()