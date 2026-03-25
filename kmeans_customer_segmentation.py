# =============================================================================
#  K-MEANS REAL-TIME EXCEL DASHBOARD
#  - Watches your Excel file for changes every 3 seconds
#  - Automatically re-clusters and redraws all charts
#
#  HOW TO RUN:
#    pip install pandas numpy matplotlib scikit-learn openpyxl watchdog
#    python kmeans_realtime.py
#
#  EXCEL FORMAT (column names must match exactly):
#    CustomerID | Genre | Age | Annual Income (k$) | Spending Score (1-100)
# =============================================================================

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.cluster import KMeans
import tkinter as tk
from tkinter import filedialog, messagebox
import os
import time
import threading

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
REFRESH_SECONDS = 3          # how often to check for Excel changes
EXCEL_PATH      = ""         # will be set by file picker or change manually:
                             # EXCEL_PATH = "C:/Users/You/data.xlsx"
COLORS = ["red", "blue", "green", "purple", "orange"]
LABELS = ["Cluster 1", "Cluster 2", "Cluster 3", "Cluster 4", "Cluster 5"]

# ─────────────────────────────────────────────────────────────────────────────
# CORE: Load Excel + Run K-Means
# ─────────────────────────────────────────────────────────────────────────────
def load_and_cluster(path):
    """Read Excel file and return (df, inertia_list, centroids, summary, counts)."""
    if path.endswith(".xlsx") or path.endswith(".xls"):
        df = pd.read_excel(path, engine="openpyxl")
    else:
        df = pd.read_csv(path)

    # Flexible column matching — handles any reasonable naming convention
    col_map = {}
    for col in df.columns:
        cl = col.lower().strip()
        if "income" in cl:
            col_map[col] = "Annual Income (k$)"
        elif "spending" in cl or ("score" in cl and "income" not in cl):
            col_map[col] = "Spending Score (1-100)"
        elif "customer" in cl or cl == "id":
            col_map[col] = "CustomerID"
        elif "genre" in cl or "gender" in cl:
            col_map[col] = "Genre"
        elif cl == "age":
            col_map[col] = "Age"
    df = df.rename(columns=col_map)

    required = ["Annual Income (k$)", "Spending Score (1-100)"]
    for r in required:
        if r not in df.columns:
            raise ValueError(f"Column '{r}' not found in Excel file.\n"
                             f"Found columns: {list(df.columns)}")

    df = df.dropna(subset=required)
    X  = df[required].values

    # Elbow
    inertia = []
    for k in range(1, min(11, len(df))):
        km = KMeans(n_clusters=k, init="k-means++", n_init=10,
                    max_iter=300, random_state=42)
        km.fit(X)
        inertia.append(km.inertia_)

    # K-Means K=5 (or fewer if not enough rows)
    k_final = min(5, len(df) // 5) if len(df) < 25 else 5
    kmeans  = KMeans(n_clusters=k_final, init="k-means++", n_init=10,
                     max_iter=300, random_state=42)
    kmeans.fit(X)
    df["Cluster"] = kmeans.labels_
    centroids     = kmeans.cluster_centers_
    summary       = df.groupby("Cluster")[required].mean().round(1)
    counts        = df["Cluster"].value_counts().sort_index()

    return df, X, inertia, centroids, summary, counts, k_final


# ─────────────────────────────────────────────────────────────────────────────
# DRAW: update all 4 subplots in place
# ─────────────────────────────────────────────────────────────────────────────
def draw_all(df, X, inertia, centroids, summary, counts, k_final,
             ax1, ax2, ax3, ax4, status_var, filepath, last_mod):

    colors = COLORS[:k_final]
    labels = LABELS[:k_final]

    for ax in [ax1, ax2, ax3, ax4]:
        ax.cla()

    # ── Elbow
    ax1.plot(range(1, len(inertia)+1), inertia, "o-",
             color="steelblue", linewidth=2.5, markersize=8,
             markerfacecolor="white", markeredgecolor="steelblue", markeredgewidth=2)
    ax1.axvline(x=k_final, color="crimson", linestyle="--",
                linewidth=1.8, label=f"Optimal K={k_final}")
    ax1.fill_between(range(1, len(inertia)+1), inertia, alpha=0.07, color="steelblue")
    ax1.set_title("Elbow Method for Optimal Clusters",
                  fontsize=12, fontweight="bold", pad=8)
    ax1.set_xlabel("Number of Clusters", fontsize=10)
    ax1.set_ylabel("WCSS (Inertia)",     fontsize=10)
    ax1.set_xticks(range(1, len(inertia)+1))
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.35)
    ax1.set_facecolor("#f9f9f9")

    # ── Cluster Size
    bars = ax2.bar(
        [f"C{i+1}" for i in range(k_final)],
        counts.values, color=colors,
        edgecolor="white", linewidth=1, alpha=0.9, width=0.6
    )
    for bar, v in zip(bars, counts.values):
        ax2.text(bar.get_x() + bar.get_width()/2,
                 bar.get_height() + 0.2, str(v),
                 ha="center", va="bottom", fontsize=11, fontweight="bold")
    ax2.set_title("Customers per Cluster", fontsize=12, fontweight="bold", pad=8)
    ax2.set_xlabel("Cluster", fontsize=10)
    ax2.set_ylabel("Count",   fontsize=10)
    ax2.set_ylim(0, counts.max() + 8)
    ax2.grid(True, alpha=0.3, axis="y")
    ax2.set_facecolor("#f9f9f9")

    # ── Avg Income vs Score
    x_pos = np.arange(k_final)
    w     = 0.38
    ax3.bar(x_pos - w/2, summary["Annual Income (k$)"], w,
            label="Avg Income (k$)",    color="steelblue", edgecolor="white", alpha=0.9)
    ax3.bar(x_pos + w/2, summary["Spending Score (1-100)"], w,
            label="Avg Spending Score", color="tomato",    edgecolor="white", alpha=0.9)
    ax3.set_title("Avg Income vs Spending Score", fontsize=12, fontweight="bold", pad=8)
    ax3.set_xlabel("Cluster", fontsize=10)
    ax3.set_ylabel("Value",   fontsize=10)
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels([f"C{i+1}" for i in range(k_final)])
    ax3.legend(fontsize=9, loc="upper left")
    ax3.grid(True, alpha=0.3, axis="y")
    ax3.set_facecolor("#f9f9f9")

    # ── Scatter
    for i in range(k_final):
        mask = df["Cluster"] == i
        ax4.scatter(
            df.loc[mask, "Annual Income (k$)"],
            df.loc[mask, "Spending Score (1-100)"],
            s=150, c=colors[i], label=labels[i],
            alpha=0.88, edgecolors="white", linewidths=0.6, zorder=3
        )
    ax4.scatter(
        centroids[:, 0], centroids[:, 1],
        s=300, c="black", marker="o",
        label="Centroids", zorder=5,
        edgecolors="white", linewidths=2
    )
    ax4.set_title("Clusters of Customers", fontsize=16, fontweight="bold", pad=12)
    ax4.set_xlabel("Annual Income (k$)",     fontsize=12)
    ax4.set_ylabel("Spending Score (1-100)", fontsize=12)
    ax4.legend(fontsize=11, framealpha=0.95, loc="upper right", edgecolor="#ccc")
    ax4.grid(True, alpha=0.3)
    ax4.set_facecolor("#f9f9f9")

    # Status bar
    mod_time = time.strftime("%H:%M:%S", time.localtime(last_mod))
    status_var.set(
        f"  ✅  {len(df)} customers  |  {k_final} clusters  |  "
        f"File: {os.path.basename(filepath)}  |  "
        f"Last updated: {mod_time}  |  "
        f"Next check in {REFRESH_SECONDS}s"
    )


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────────────────────────────────────
def main():
    global EXCEL_PATH

    # ── Tkinter root
    root = tk.Tk()
    root.title("K-Means Real-Time Excel Dashboard")
    root.configure(bg="white")
    screen_w = root.winfo_screenwidth()
    screen_h = root.winfo_screenheight()
    win_w    = min(int(screen_w * 0.95), 1600)
    win_h    = min(int(screen_h * 0.92), 950)
    root.geometry(f"{win_w}x{win_h}+{(screen_w-win_w)//2}+{(screen_h-win_h)//2}")

    # ── Top bar
    topbar = tk.Frame(root, bg="#2c3e50", pady=6)
    topbar.pack(side=tk.TOP, fill=tk.X)

    tk.Label(topbar, text="K-Means Real-Time Excel Dashboard",
             bg="#2c3e50", fg="white",
             font=("Arial", 14, "bold")).pack(side=tk.LEFT, padx=16)

    file_label = tk.Label(topbar, text="No file selected",
                          bg="#2c3e50", fg="#aaa",
                          font=("Arial", 10))
    file_label.pack(side=tk.LEFT, padx=10)

    def pick_file():
        path = filedialog.askopenfilename(
            title="Select Excel or CSV file",
            filetypes=[("Excel files", "*.xlsx *.xls"),
                       ("CSV files",   "*.csv"),
                       ("All files",   "*.*")]
        )
        if path:
            state["filepath"]  = path
            state["last_mod"]  = 0   # force immediate redraw
            file_label.config(text=os.path.basename(path), fg="white")

    tk.Button(topbar, text="📂  Open Excel / CSV", command=pick_file,
              bg="#27ae60", fg="white", font=("Arial", 10, "bold"),
              relief="flat", padx=12, pady=4,
              cursor="hand2").pack(side=tk.RIGHT, padx=12)

    # ── Status bar
    status_var = tk.StringVar(value="  Open an Excel or CSV file to begin...")
    status_bar = tk.Label(root, textvariable=status_var,
                          bg="#1a252f", fg="#00e5a0",
                          font=("Courier", 9), anchor="w", pady=5)
    status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    # ── Matplotlib figure
    fig = plt.figure(figsize=(20, 12), facecolor="white")
    fig.text(0.5, 0.97,
             "K-Means Customer Segmentation Dashboard",
             ha="center", va="top",
             fontsize=20, fontweight="bold", color="#111111")

    gs = gridspec.GridSpec(2, 3, figure=fig,
                           top=0.90, bottom=0.07,
                           left=0.07, right=0.97,
                           hspace=0.50, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    ax4 = fig.add_subplot(gs[1, :])

    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    # ── Shared state
    state = {"filepath": EXCEL_PATH, "last_mod": 0}

    # ── Background watcher thread
    def watcher():
        while True:
            fp = state.get("filepath", "")
            if fp and os.path.exists(fp):
                try:
                    mtime = os.path.getmtime(fp)
                    if mtime != state["last_mod"]:
                        state["last_mod"] = mtime
                        result = load_and_cluster(fp)
                        df, X, inertia, centroids, summary, counts, k_final = result

                        def redraw():
                            draw_all(df, X, inertia, centroids,
                                     summary, counts, k_final,
                                     ax1, ax2, ax3, ax4,
                                     status_var, fp, mtime)
                            canvas.draw()

                        root.after(0, redraw)   # safe GUI update from thread

                except Exception as e:
                    err = str(e)
                    root.after(0, lambda: status_var.set(f"  ❌  Error: {err}"))

            time.sleep(REFRESH_SECONDS)

    t = threading.Thread(target=watcher, daemon=True)
    t.start()

    # If EXCEL_PATH is hardcoded at the top, load immediately
    if EXCEL_PATH and os.path.exists(EXCEL_PATH):
        state["filepath"] = EXCEL_PATH
        file_label.config(text=os.path.basename(EXCEL_PATH), fg="white")

    root.mainloop()


if __name__ == "__main__":
    main()