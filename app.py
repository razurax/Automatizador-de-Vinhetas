import os
import shutil
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
CHANNELS = 2
MP3_BITRATES = {"Excelente — 320 kbps": "320", "Boa — 256 kbps": "256", "Baixa — 160 kbps": "160"}

# Evita abrir uma janela preta do FFmpeg no Windows e mantém stdout/stderr capturados.
def ffmpeg_run_options():
    options = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
    if os.name == "nt":
        options["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return options

def ffmpeg_executable():
    """Localiza o FFmpeg incluído no executável ou instalado no sistema."""
    bundled = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if bundled.is_file():
        return str(bundled)
    found = shutil.which("ffmpeg")
    if found:
        return found
    raise RuntimeError(
        "O FFmpeg não foi encontrado. Este pacote deveria trazer o FFmpeg junto. "
        "Se o problema continuar, reinstale o programa completo."
    )

def require_ffmpeg():
    return ffmpeg_executable()

def decode_audio(path):
    cmd = [
        ffmpeg_executable(), "-nostdin", "-hide_banner", "-v", "error", "-i", str(path),
        "-f", "f32le", "-acodec", "pcm_f32le",
        "-ar", str(SR), "-ac", str(CHANNELS), "pipe:1"
    ]
    proc = subprocess.run(cmd, **ffmpeg_run_options())
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="ignore")[-1500:])
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError(f"O FFmpeg não conseguiu decodificar áudio de:\n{path}\n\nVerifique se o arquivo não está corrompido e se o FFmpeg instalado é uma versão completa. Nenhum áudio foi recebido do FFmpeg.")
    return audio.reshape(-1, CHANNELS).copy()

def beat_times_for(mono):
    """Retorna tempos aproximados das batidas; vazio se a análise falhar."""
    try:
        import librosa
        y = mono[::2].astype(np.float32)
        tempo, beat_frames = librosa.beat.beat_track(
            y=y, sr=SR // 2, hop_length=512, units="time"
        )
        return np.asarray(beat_frames, dtype=float)
    except Exception:
        return np.array([], dtype=float)

def estimate_first_vocal(music):
    """
    Estimativa heurística da primeira entrada vocal usando pYIN.
    Não é separação de voz: instrumentos melódicos podem gerar falsos positivos.
    Retorna (tempo_em_segundos, nível_de_confiança, método).
    """
    import librosa

    mono = music.mean(axis=1)[::2].astype(np.float32)  # 22,05 kHz
    max_samples = min(len(mono), 90 * (SR // 2))
    y = mono[:max_samples]
    if len(y) < 2 * (SR // 2):
        return None, 0.0, "faixa curta para estimativa vocal"

    sr = SR // 2
    hop = 256
    frame_length = 2048
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=librosa.note_to_hz("D2"),
        fmax=librosa.note_to_hz("C6"),
        sr=sr,
        frame_length=frame_length,
        hop_length=hop,
        fill_na=np.nan
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop)[0]
    usable = min(len(f0), len(rms), len(times))
    f0 = f0[:usable]
    voiced_flag = voiced_flag[:usable]
    voiced_prob = voiced_prob[:usable]
    rms = rms[:usable]
    times = times[:usable]

    # Filtra silêncio e notas isoladas; exige uma sequência sustentada de quadros.
    energy_floor = max(float(np.percentile(rms, 60)) * 0.22, 0.003)
    mask = (
        voiced_flag
        & np.isfinite(f0)
        & (f0 >= 75)
        & (f0 <= 1000)
        & (voiced_prob >= 0.60)
        & (rms >= energy_floor)
    )
    # Ignora os primeiros 0,7 s para reduzir falsos positivos de ruídos de início.
    mask &= times >= 0.7
    min_run = max(1, int(0.45 / (hop / sr)))
    run_start = None
    run_len = 0
    for i, is_candidate in enumerate(mask):
        if is_candidate:
            if run_start is None:
                run_start = i
            run_len += 1
            if run_len >= min_run:
                start_time = float(times[run_start])
                confidence = float(np.mean(voiced_prob[run_start:i + 1]))
                return start_time, confidence, "pYIN / estimativa de periodicidade vocal"
        else:
            run_start = None
            run_len = 0
    return None, 0.0, "nenhuma entrada vocal estimada com confiança"

def nearest_beat(target, beats, lower, upper):
    candidates = beats[(beats >= lower) & (beats <= upper)]
    if len(candidates) == 0:
        return float(np.clip(target, lower, upper))
    return float(candidates[np.argmin(np.abs(candidates - target))])

def choose_intro_position(music, intro_duration):
    duration = len(music) / SR
    vocal_time, confidence, method = estimate_first_vocal(music)
    if vocal_time is None:
        # Fallback conservador: início da faixa, em vez de colocar a vinheta no meio.
        return 0.0, None, 0.0, method + "; fallback para o início da faixa"

    # A vinheta termina aproximadamente 0,4 s antes do primeiro vocal estimado.
    target_start = vocal_time - intro_duration - 0.4
    start = max(0.0, target_start)

    # Se houver espaço suficiente antes do vocal, encaixa a entrada em uma batida próxima.
    if start > 0.5:
        mono = music.mean(axis=1)
        beats = beat_times_for(mono)
        start = nearest_beat(start, beats, max(0.0, start - 1.2), min(duration - intro_duration, start + 1.2))
    return start, vocal_time, confidence, method

def choose_second_position(music, sting_duration, where, intro_end=None):
    duration = len(music) / SR
    lower = max(12.0, (intro_end or 0.0) + 12.0)
    upper = duration - sting_duration - 3.0
    if upper <= lower:
        raise RuntimeError(
            "A faixa é curta demais para inserir a segunda vinheta sem deixá-la muito próxima da primeira."
        )
    if where == "No final":
        target = max(lower, duration - sting_duration - 8.0)
        search_low = max(lower, target - 12.0)
        search_high = min(upper, target + 3.0)
    else:
        target = duration * 0.55
        search_low = max(lower, target - 12.0)
        search_high = min(upper, target + 12.0)
    mono = music.mean(axis=1)
    beats = beat_times_for(mono)
    return nearest_beat(target, beats, search_low, search_high)

def mix_track(music, insertions, music_level, fade_seconds):
    """
    insertions: lista de (audio_da_vinheta, início_em_segundos, volume_percentual).
    Aplica uma única curva de ducking à música e depois soma as vinhetas.
    """
    out = music.copy()
    gain = np.ones(len(out), dtype=np.float32)
    fade = max(0, int(fade_seconds * SR))
    music_gain = float(music_level) / 100.0
    prepared = []

    for voice, start_sec, voice_level in insertions:
        start = int(round(start_sec * SR))
        end = start + len(voice)
        if start < 0 or end > len(out):
            raise RuntimeError("Uma vinheta ultrapassaria o início ou o final da música.")
        prepared.append((voice * (float(voice_level) / 100.0), start, end))

        duck_start = max(0, start - fade)
        duck_end = min(len(out), end + fade)
        if fade > 0 and start > duck_start:
            ramp = np.linspace(1.0, music_gain, start - duck_start, endpoint=False, dtype=np.float32)
            gain[duck_start:start] = np.minimum(gain[duck_start:start], ramp)
        gain[start:end] = np.minimum(gain[start:end], music_gain)
        if fade > 0 and duck_end > end:
            ramp = np.linspace(music_gain, 1.0, duck_end - end, endpoint=True, dtype=np.float32)
            gain[end:duck_end] = np.minimum(gain[end:duck_end], ramp)

    out *= gain[:, None]
    for voice, start, end in prepared:
        out[start:end] += voice

    peak = float(np.max(np.abs(out)))
    if peak > 0.999:
        out *= (0.999 / peak)
    return np.clip(out, -1.0, 1.0)

def export_audio(audio, output_path, bitrate="320"):
    temp_wav = output_path.with_name(output_path.stem + "_temp.wav")
    sf.write(str(temp_wav), audio, SR, subtype="PCM_16")
    if output_path.suffix.lower() == ".wav":
        os.replace(temp_wav, output_path)
        return f"WAV PCM 16-bit (sem bitrate MP3)"
    cmd = [
        ffmpeg_executable(), "-nostdin", "-hide_banner", "-y", "-v", "error", "-i", str(temp_wav),
        "-codec:a", "libmp3lame", "-b:a", f"{bitrate}k",
        "-ar", str(SR), str(output_path)
    ]
    proc = subprocess.run(cmd, **ffmpeg_run_options())
    try:
        temp_wav.unlink(missing_ok=True)
    except Exception:
        pass
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="ignore")[-1500:])
    return f"MP3 CBR {bitrate} kbps"

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Automatizador de Vinhetas 1.3")
        self.geometry("1040x850")
        self.minsize(700, 520)
        self.configure(bg="#f4f6f8")
        self.music_files = []
        self.intro_file = None
        self.second_file = None
        # Overrides são armazenados em segundos e separados por tipo de vinheta.
        self.manual_times = {"intro": {}, "second": {}}
        self.output_dir = str(Path.home() / "Music" / "Vinhetas_Processadas")
        self._build()

    def _build(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("TFrame", background="#f4f6f8")
        style.configure("TLabel", background="#f4f6f8", foreground="#1f2937", font=("Segoe UI", 10))
        style.configure("Title.TLabel", font=("Segoe UI", 23, "bold"), foreground="#111827")
        style.configure("Sub.TLabel", font=("Segoe UI", 9), foreground="#6b7280")
        style.configure("TButton", font=("Segoe UI", 10), padding=7)
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"), padding=10,
                        background="#2563eb", foreground="#ffffff")
        style.map("Accent.TButton", background=[("active", "#1d4ed8")])
        style.configure("Treeview", rowheight=25, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

        # Área principal rolável: mantém todos os controles acessíveis em telas menores.
        scroll_container = ttk.Frame(self)
        scroll_container.pack(fill="both", expand=True)
        canvas = tk.Canvas(scroll_container, bg="#f4f6f8", highlightthickness=0)
        scrollbar = ttk.Scrollbar(scroll_container, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas.pack(side="left", fill="both", expand=True)

        root = ttk.Frame(canvas, padding=16)
        root_window = canvas.create_window((0, 0), window=root, anchor="nw")

        def update_scroll_region(_event=None):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def fit_content_width(event):
            canvas.itemconfigure(root_window, width=event.width)

        root.bind("<Configure>", update_scroll_region)
        canvas.bind("<Configure>", fit_content_width)

        def scroll_with_mouse(event):
            if getattr(event, "delta", 0):
                canvas.yview_scroll(int(-event.delta / 120) or (-1 if event.delta > 0 else 1), "units")
            elif getattr(event, "num", None) == 4:
                canvas.yview_scroll(-1, "units")
            elif getattr(event, "num", None) == 5:
                canvas.yview_scroll(1, "units")

        # A rolagem funciona com a roda do mouse e permanece disponível ao maximizar.
        self.bind_all("<MouseWheel>", scroll_with_mouse)
        self.bind_all("<Button-4>", scroll_with_mouse)
        self.bind_all("<Button-5>", scroll_with_mouse)

        ttk.Label(root, text="Automatizador de Vinhetas", style="Title.TLabel").pack(anchor="w")
        ttk.Label(root, text="@Razura_Oficial", style="Sub.TLabel").pack(anchor="w")
        ttk.Label(root, text="VERSÃO 1.3  •  DUAS VINHETAS  •  TEMPO AUTOMÁTICO OU MANUAL",
                  style="Sub.TLabel").pack(anchor="w", pady=(2, 12))

        music_box = ttk.LabelFrame(root, text="  1. Lista de músicas  ", padding=9)
        music_box.pack(fill="both", expand=True)
        list_frame = ttk.Frame(music_box)
        list_frame.pack(fill="both", expand=True)
        self.music_tree = ttk.Treeview(list_frame, columns=("name", "path"), show="headings", height=6,
                                       selectmode="browse")
        self.music_tree.heading("name", text="Música selecionada")
        self.music_tree.heading("path", text="Local do arquivo")
        self.music_tree.column("name", width=260, anchor="w")
        self.music_tree.column("path", width=600, anchor="w")
        scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.music_tree.yview)
        self.music_tree.configure(yscrollcommand=scroll.set)
        self.music_tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        music_actions = ttk.Frame(music_box)
        music_actions.pack(fill="x", pady=(8, 0))
        self.music_label = ttk.Label(music_actions, text="0 música(s) adicionada(s)", style="Sub.TLabel")
        self.music_label.pack(side="left")
        ttk.Button(music_actions, text="Adicionar músicas", command=self.add_music).pack(side="right")
        ttk.Button(music_actions, text="Remover selecionada", command=self.remove_selected_music).pack(side="right", padx=6)
        ttk.Button(music_actions, text="Limpar lista", command=self.clear_music).pack(side="right")

        stings = ttk.Frame(root)
        stings.pack(fill="x", pady=10)
        intro_box = ttk.LabelFrame(stings, text="  2. Vinheta da equipe  ", padding=10)
        intro_box.pack(side="left", fill="both", expand=True, padx=(0, 6))
        self.intro_label = ttk.Label(intro_box, text="Opcional: carregar vinheta da equipe", wraplength=400)
        self.intro_label.pack(anchor="w", pady=(0, 7))
        ttk.Button(intro_box, text="Carregar vinheta da equipe", command=self.add_intro).pack(anchor="w")
        ttk.Button(intro_box, text="Selecionar tempo", command=lambda: self.open_time_editor("intro")).pack(anchor="w", pady=(7, 0))
        self.intro_time_label = ttk.Label(intro_box, text="Sem horários manuais — posicionamento automático", style="Sub.TLabel", wraplength=420)
        self.intro_time_label.pack(anchor="w", pady=(6, 0))

        second_box = ttk.LabelFrame(stings, text="  3. Vinheta do DJ  ", padding=10)
        second_box.pack(side="left", fill="both", expand=True, padx=(6, 0))
        self.second_label = ttk.Label(second_box, text="Opcional: carregar vinheta do DJ", wraplength=400)
        self.second_label.pack(anchor="w", pady=(0, 7))
        ttk.Button(second_box, text="Carregar vinheta do DJ", command=self.add_second).pack(anchor="w")
        ttk.Button(second_box, text="Selecionar tempo", command=lambda: self.open_time_editor("second")).pack(anchor="w", pady=(7, 0))
        self.second_time_label = ttk.Label(second_box, text="Sem horários manuais — posicionamento automático", style="Sub.TLabel", wraplength=420)
        self.second_time_label.pack(anchor="w", pady=(6, 0))

        second_pos = ttk.LabelFrame(root, text="  Posição automática da vinheta do DJ  ", padding=8)
        second_pos.pack(fill="x")
        self.second_position = tk.StringVar(value="No meio")
        ttk.Radiobutton(second_pos, text="No meio da música", variable=self.second_position,
                        value="No meio").pack(side="left", padx=(4, 18))
        ttk.Radiobutton(second_pos, text="No final da música", variable=self.second_position,
                        value="No final").pack(side="left")
        ttk.Label(second_pos, text="(usada somente nas músicas sem horário manual)", style="Sub.TLabel").pack(side="left", padx=12)

        settings = ttk.LabelFrame(root, text="  4. Mixagem e exportação  ", padding=9)
        settings.pack(fill="x", pady=10)
        row1 = ttk.Frame(settings); row1.pack(fill="x", pady=3)
        ttk.Label(row1, text="Volume da música durante as vinhetas (%):").pack(side="left")
        self.music_level = tk.IntVar(value=10)
        ttk.Spinbox(row1, from_=0, to=100, increment=5, width=6, textvariable=self.music_level).pack(side="left", padx=7)
        ttk.Label(row1, text="Volume das vinhetas (%):").pack(side="left", padx=(14, 0))
        self.voice_level = tk.IntVar(value=100)
        ttk.Spinbox(row1, from_=0, to=200, increment=5, width=6, textvariable=self.voice_level).pack(side="left", padx=7)
        row2 = ttk.Frame(settings); row2.pack(fill="x", pady=3)
        ttk.Label(row2, text="Fade de redução/retorno (segundos):").pack(side="left")
        self.fade = tk.DoubleVar(value=1.0)
        ttk.Spinbox(row2, from_=0, to=5, increment=0.5, width=6, textvariable=self.fade).pack(side="left", padx=7)
        row3 = ttk.Frame(settings); row3.pack(fill="x", pady=3)
        ttk.Label(row3, text="Formato:").pack(side="left")
        self.format = tk.StringVar(value="MP3")
        ttk.Combobox(row3, textvariable=self.format, values=["MP3", "WAV"], state="readonly", width=8).pack(side="left", padx=7)
        ttk.Label(row3, text="Qualidade MP3:").pack(side="left", padx=(14, 0))
        self.quality = tk.StringVar(value="Excelente — 320 kbps")
        self.quality_box = ttk.Combobox(row3, textvariable=self.quality, values=list(MP3_BITRATES.keys()), state="readonly", width=22)
        self.quality_box.pack(side="left", padx=7)
        ttk.Label(row3, text="(WAV não usa bitrate MP3)", style="Sub.TLabel").pack(side="left", padx=5)

        out = ttk.LabelFrame(root, text="  5. Pasta de destino  ", padding=8)
        out.pack(fill="x")
        self.out_label = ttk.Label(out, text=self.output_dir, wraplength=760)
        self.out_label.pack(side="left", fill="x", expand=True)
        ttk.Button(out, text="Escolher pasta", command=self.choose_output).pack(side="right")
        actions = ttk.Frame(root); actions.pack(fill="x", pady=(10, 5))
        self.start_btn = ttk.Button(actions, text="ANALISAR E PROCESSAR", style="Accent.TButton", command=self.start)
        self.start_btn.pack(side="left")
        self.progress = ttk.Progressbar(actions, mode="determinate")
        self.progress.pack(side="left", fill="x", expand=True, padx=(12, 0))
        self.log = tk.Text(root, height=7, wrap="word", bg="#ffffff", fg="#374151", relief="solid", bd=1, font=("Consolas", 9))
        self.log.pack(fill="both", expand=True, pady=(5, 0))
        self.write_log("Pronto. Adicione as músicas e carregue uma ou as duas vinhetas.")
        self.write_log("Horários manuais substituem a análise automática somente na música escolhida.")

    def write_log(self, message):
        self.log.insert("end", message + "\n")
        self.log.see("end")

    def refresh_music_list(self):
        for item in self.music_tree.get_children(): self.music_tree.delete(item)
        for f in self.music_files:
            self.music_tree.insert("", "end", iid=f, values=(Path(f).name, f))
        self.music_label.config(text=f"{len(self.music_files)} música(s) adicionada(s)")
        self.update_time_labels()

    def update_time_labels(self):
        for key, widget in (("intro", self.intro_time_label), ("second", self.second_time_label)):
            values = self.manual_times[key]
            if not values:
                text = "Sem horários manuais — posicionamento automático"
            else:
                text = f"{len(values)} horário(s) manual(is) configurado(s)"
            widget.config(text=text)

    def add_music(self):
        files = filedialog.askopenfilenames(title="Selecione as músicas",
            filetypes=[("Arquivos de áudio", "*.mp3 *.wav *.flac *.m4a *.aac *.ogg"), ("Todos", "*.*")])
        added = 0
        for f in files:
            if f not in self.music_files:
                self.music_files.append(f); added += 1
        self.refresh_music_list()
        if added: self.write_log(f"{added} música(s) adicionada(s).")

    def remove_selected_music(self):
        selected = self.music_tree.selection()
        if not selected:
            messagebox.showinfo("Remover música", "Selecione uma música na lista primeiro."); return
        f = selected[0]
        self.music_files = [x for x in self.music_files if x != f]
        self.manual_times["intro"].pop(f, None)
        self.manual_times["second"].pop(f, None)
        self.refresh_music_list()
        self.write_log(f"Música removida da lista: {Path(f).name}")

    def clear_music(self):
        self.music_files = []
        self.manual_times = {"intro": {}, "second": {}}
        self.refresh_music_list()
        self.write_log("Lista de músicas limpa.")

    def add_intro(self):
        f = filedialog.askopenfilename(title="Selecione a vinheta de entrada da equipe",
            filetypes=[("Arquivos de áudio", "*.mp3 *.wav *.flac *.m4a *.aac *.ogg"), ("Todos", "*.*")])
        if f:
            self.intro_file = f; self.intro_label.config(text=Path(f).name)
            self.write_log(f"Vinheta da equipe: {Path(f).name}")

    def add_second(self):
        f = filedialog.askopenfilename(title="Selecione a vinheta do DJ",
            filetypes=[("Arquivos de áudio", "*.mp3 *.wav *.flac *.m4a *.aac *.ogg"), ("Todos", "*.*")])
        if f:
            self.second_file = f; self.second_label.config(text=Path(f).name)
            self.write_log(f"Vinheta do DJ: {Path(f).name}")

    @staticmethod
    def parse_time(value):
        parts = value.strip().split(":")
        if len(parts) == 1:
            seconds = float(parts[0].replace(",", "."))
        elif len(parts) == 2:
            seconds = int(parts[0]) * 60 + float(parts[1].replace(",", "."))
        elif len(parts) == 3:
            seconds = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2].replace(",", "."))
        else:
            raise ValueError("Use segundos, MM:SS ou HH:MM:SS.")
        if seconds < 0: raise ValueError("O tempo não pode ser negativo.")
        return seconds

    @staticmethod
    def format_time(seconds):
        whole = int(seconds); minutes, secs = divmod(whole, 60)
        return f"{minutes:02d}:{secs:02d}"

    def open_time_editor(self, slot):
        if not self.music_files:
            messagebox.showwarning("Sem músicas", "Adicione músicas antes de selecionar os tempos."); return
        label = "vinheta da equipe" if slot == "intro" else "vinheta do DJ"
        win = tk.Toplevel(self); win.title(f"Selecionar tempo — {label}"); win.geometry("650x440")
        win.transient(self); win.grab_set()
        frame = ttk.Frame(win, padding=14); frame.pack(fill="both", expand=True)
        ttk.Label(frame, text=f"Escolha a música para definir o início da {label}.", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Label(frame, text="O tempo informado é o ponto em que a vinheta começa a tocar. Ex.: 01:35", style="Sub.TLabel").pack(anchor="w", pady=(3, 9))
        treeframe = ttk.Frame(frame); treeframe.pack(fill="both", expand=True)
        tree = ttk.Treeview(treeframe, columns=("song", "time"), show="headings", height=9, selectmode="browse")
        tree.heading("song", text="Música"); tree.heading("time", text="Início manual")
        tree.column("song", width=420); tree.column("time", width=130, anchor="center")
        sb = ttk.Scrollbar(treeframe, orient="vertical", command=tree.yview); tree.configure(yscrollcommand=sb.set)
        tree.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        for f in self.music_files:
            current = self.manual_times[slot].get(f)
            tree.insert("", "end", iid=f, values=(Path(f).name, self.format_time(current) if current is not None else "Automático"))
        editor = ttk.Frame(frame); editor.pack(fill="x", pady=10)
        ttk.Label(editor, text="Início da vinheta (MM:SS):").pack(side="left")
        time_var = tk.StringVar()
        entry = ttk.Entry(editor, textvariable=time_var, width=14); entry.pack(side="left", padx=8)
        status = ttk.Label(editor, text="Selecione uma música na lista.", style="Sub.TLabel"); status.pack(side="left", padx=5)
        selected = {"path": None}
        def on_select(_event=None):
            chosen = tree.selection()
            if not chosen: return
            f = chosen[0]; selected["path"] = f
            val = self.manual_times[slot].get(f)
            time_var.set(self.format_time(val) if val is not None else "")
            status.config(text="Tempo atual carregado" if val is not None else "Sem tempo manual")
        tree.bind("<<TreeviewSelect>>", on_select)
        def save_time():
            f = selected["path"]
            if not f:
                messagebox.showinfo("Selecione uma música", "Clique em uma música da lista.", parent=win); return
            raw = time_var.get().strip()
            try: seconds = self.parse_time(raw)
            except Exception as e:
                messagebox.showerror("Tempo inválido", str(e), parent=win); return
            self.manual_times[slot][f] = seconds
            tree.set(f, "time", self.format_time(seconds))
            status.config(text="Horário salvo para esta música")
            self.update_time_labels()
            self.write_log(f"Tempo manual ({label}) para {Path(f).name}: {self.format_time(seconds)}")
        def use_auto():
            f = selected["path"]
            if not f:
                messagebox.showinfo("Selecione uma música", "Clique em uma música da lista.", parent=win); return
            self.manual_times[slot].pop(f, None)
            time_var.set(""); tree.set(f, "time", "Automático")
            status.config(text="Voltará ao posicionamento automático")
            self.update_time_labels()
            self.write_log(f"Tempo manual removido ({label}): {Path(f).name}")
        buttons = ttk.Frame(frame); buttons.pack(fill="x")
        ttk.Button(buttons, text="Salvar tempo", command=save_time).pack(side="left")
        ttk.Button(buttons, text="Usar automático nesta música", command=use_auto).pack(side="left", padx=8)
        ttk.Button(buttons, text="Fechar", command=win.destroy).pack(side="right")

    def choose_output(self):
        folder = filedialog.askdirectory(title="Escolha a pasta de destino")
        if folder:
            self.output_dir = folder; self.out_label.config(text=folder)

    def start(self):
        if not self.music_files:
            messagebox.showwarning("Faltam músicas", "Adicione pelo menos uma música."); return
        if not self.intro_file and not self.second_file:
            messagebox.showwarning("Faltam vinhetas", "Carregue pelo menos uma das duas vinhetas."); return
        try:
            if not 0 <= int(self.music_level.get()) <= 100: raise ValueError()
            if not 0 <= int(self.voice_level.get()) <= 200: raise ValueError()
            if not 0 <= float(self.fade.get()) <= 5: raise ValueError()
        except Exception:
            messagebox.showerror("Configuração inválida", "Confira os valores de volume e fade."); return
        # Captura as opções antes de iniciar a thread.
        self._job = {"files": list(self.music_files), "manual": {k: dict(v) for k, v in self.manual_times.items()},
                     "music_level": int(self.music_level.get()), "voice_level": int(self.voice_level.get()),
                     "fade": float(self.fade.get()), "fmt": self.format.get().lower(),
                     "bitrate": MP3_BITRATES[self.quality.get()], "second_where": self.second_position.get(),
                     "output_dir": self.output_dir, "intro_file": self.intro_file, "second_file": self.second_file}
        self.start_btn.config(state="disabled")
        self.progress["maximum"] = len(self._job["files"]); self.progress["value"] = 0
        threading.Thread(target=self.process_all, daemon=True).start()

    def process_all(self):
        job = self._job
        try:
            require_ffmpeg(); os.makedirs(job["output_dir"], exist_ok=True)
            intro = decode_audio(job["intro_file"]) if job["intro_file"] else None
            second = decode_audio(job["second_file"]) if job["second_file"] else None
            success = 0
            for index, file in enumerate(job["files"], start=1):
                name = Path(file).stem
                self.after(0, lambda i=index, total=len(job["files"]), n=name: self.write_log(f"\n[{i}/{total}] Analisando: {n}"))
                music = decode_audio(file); duration = len(music) / SR
                insertions = []; intro_end = None
                if intro is not None:
                    intro_duration = len(intro) / SR
                    manual = job["manual"]["intro"].get(file)
                    if manual is not None:
                        intro_pos = manual
                        msg = f"Vinheta da equipe em tempo manual: {intro_pos:.2f}s."
                    else:
                        intro_pos, vocal_time, confidence, method = choose_intro_position(music, intro_duration)
                        msg = (f"Entrada vocal estimada em {vocal_time:.1f}s; equipe inicia em {intro_pos:.1f}s; confiança {confidence:.2f}." if vocal_time is not None
                               else f"Entrada vocal não identificada; equipe no início. ({method})")
                    if intro_pos + intro_duration > duration:
                        raise RuntimeError(f"{name}: o horário da vinheta da equipe ultrapassa o final da música.")
                    insertions.append((intro, intro_pos, job["voice_level"])); intro_end = intro_pos + intro_duration
                    self.after(0, lambda m=msg: self.write_log(m))
                if second is not None:
                    second_duration = len(second) / SR
                    manual = job["manual"]["second"].get(file)
                    if manual is not None:
                        second_pos = manual
                        msg = f"Vinheta do DJ em tempo manual: {second_pos:.2f}s."
                    else:
                        second_pos = choose_second_position(music, second_duration, job["second_where"], intro_end)
                        msg = f"Vinheta do DJ posicionada automaticamente ({job['second_where'].lower()}): {second_pos:.1f}s."
                    if second_pos + second_duration > duration:
                        raise RuntimeError(f"{name}: o horário da vinheta do DJ ultrapassa o final da música.")
                    insertions.append((second, second_pos, job["voice_level"]))
                    self.after(0, lambda m=msg: self.write_log(m))
                intervals = sorted((p, p + len(v) / SR) for v, p, _ in insertions)
                for a, b in zip(intervals, intervals[1:]):
                    if b[0] < a[1] + 4.0:
                        raise RuntimeError(f"{name}: as vinhetas ficaram sobrepostas ou próximas demais (menos de 4 segundos). Ajuste os tempos manuais.")
                mixed = mix_track(music, insertions, job["music_level"], job["fade"])
                output = Path(job["output_dir"]) / f"{name}_com_vinhetas.{job['fmt']}"
                actual_quality = export_audio(mixed, output, job["bitrate"])
                self.after(0, lambda p=output, q=actual_quality: self.write_log(f"Exportado: {p.name} — {q}"))
                self.after(0, lambda v=index: self.progress.configure(value=v)); success += 1
            self.after(0, lambda n=success: messagebox.showinfo("Concluído", f"{n} música(s) processada(s).\nArquivos salvos em:\n{job['output_dir']}"))
        except Exception as exc:
            self.after(0, lambda e=str(exc): messagebox.showerror("Erro no processamento", e))
            self.after(0, lambda e=str(exc): self.write_log("ERRO: " + e))
        finally:
            self.after(0, lambda: self.start_btn.config(state="normal"))

if __name__ == "__main__":
    App().mainloop()
