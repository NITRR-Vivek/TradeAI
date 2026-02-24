"""
Control panel for playback controls.
Includes play/pause, speed slider, reset, and progress bar.
"""

import tkinter as tk
from tkinter import ttk
from typing import Callable, Optional
from config import config


class ControlPanel(ttk.Frame):
    """
    Playback control panel for the trading simulation.
    
    Features:
    - Play/Pause button
    - Speed slider (0.5x to 10x)
    - Reset button
    - Progress bar with current position
    - Date/time display
    """
    
    def __init__(
        self,
        parent,
        on_play: Callable = None,
        on_pause: Callable = None,
        on_reset: Callable = None,
        on_speed_change: Callable = None,
        **kwargs
    ):
        """
        Initialize control panel.
        
        Args:
            parent: Parent Tkinter widget.
            on_play: Callback when play is pressed.
            on_pause: Callback when pause is pressed.
            on_reset: Callback when reset is pressed.
            on_speed_change: Callback when speed changes (receives speed value).
        """
        super().__init__(parent, **kwargs)
        
        self.cfg = config.ui
        self.on_play = on_play
        self.on_pause = on_pause
        self.on_reset = on_reset
        self.on_speed_change = on_speed_change
        
        self.is_playing = False
        self.current_bar = 0
        self.total_bars = 0
        
        # Configure styles
        self._setup_styles()
        
        # Create widgets
        self._create_widgets()
    
    def _setup_styles(self):
        """Setup ttk styles for the control panel."""
        self.style = ttk.Style()
        
        self.style.configure(
            'Control.TFrame',
            background=self.cfg.panel_bg
        )
        self.style.configure(
            'Control.TButton',
            font=('Segoe UI', 10),
            padding=5
        )
        self.style.configure(
            'Control.TLabel',
            background=self.cfg.panel_bg,
            foreground=self.cfg.fg_color,
            font=('Consolas', 9)
        )
        self.style.configure(
            'Control.Horizontal.TScale',
            background=self.cfg.panel_bg
        )
        self.style.configure(
            'Control.Horizontal.TProgressbar',
            background=self.cfg.accent_color,
            troughcolor=self.cfg.bg_color
        )
        
        self.configure(style='Control.TFrame', padding=10)
    
    def _create_widgets(self):
        """Create all control widgets."""
        # Main container
        main_frame = ttk.Frame(self, style='Control.TFrame')
        main_frame.pack(fill=tk.X)
        
        # Left side: Playback buttons
        button_frame = ttk.Frame(main_frame, style='Control.TFrame')
        button_frame.pack(side=tk.LEFT, padx=(0, 20))
        
        self.play_btn = ttk.Button(
            button_frame,
            text="▶ Play",
            command=self._toggle_play,
            style='Control.TButton',
            width=10
        )
        self.play_btn.pack(side=tk.LEFT, padx=2)
        
        self.reset_btn = ttk.Button(
            button_frame,
            text="⏮ Reset",
            command=self._on_reset,
            style='Control.TButton',
            width=10
        )
        self.reset_btn.pack(side=tk.LEFT, padx=2)
        
        # Center: Speed control
        speed_frame = ttk.Frame(main_frame, style='Control.TFrame')
        speed_frame.pack(side=tk.LEFT, padx=20)
        
        ttk.Label(
            speed_frame,
            text="Speed:",
            style='Control.TLabel'
        ).pack(side=tk.LEFT)
        
        self.speed_var = tk.DoubleVar(value=self.cfg.default_speed)
        self.speed_slider = ttk.Scale(
            speed_frame,
            from_=self.cfg.min_speed,
            to=self.cfg.max_speed,
            orient=tk.HORIZONTAL,
            variable=self.speed_var,
            command=self._on_speed_change,
            length=150,
            style='Control.Horizontal.TScale'
        )
        self.speed_slider.pack(side=tk.LEFT, padx=5)
        
        self.speed_label = ttk.Label(
            speed_frame,
            text=f"{self.cfg.default_speed:.1f} bars/sec",
            style='Control.TLabel',
            width=12
        )
        self.speed_label.pack(side=tk.LEFT)
        
        # Right side: Progress info
        progress_frame = ttk.Frame(main_frame, style='Control.TFrame')
        progress_frame.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(20, 0))
        
        self.progress_label = ttk.Label(
            progress_frame,
            text="Bar: 0 / 0",
            style='Control.TLabel'
        )
        self.progress_label.pack(side=tk.LEFT)
        
        self.progress_bar = ttk.Progressbar(
            progress_frame,
            orient=tk.HORIZONTAL,
            mode='determinate',
            style='Control.Horizontal.TProgressbar',
            length=200
        )
        self.progress_bar.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)
        
        self.date_label = ttk.Label(
            progress_frame,
            text="Date: --",
            style='Control.TLabel',
            width=25
        )
        self.date_label.pack(side=tk.RIGHT)
    
    def _toggle_play(self):
        """Toggle between play and pause."""
        if self.is_playing:
            self._pause()
        else:
            self._play()
    
    def _play(self):
        """Start playback."""
        self.is_playing = True
        self.play_btn.configure(text="⏸ Pause")
        if self.on_play:
            self.on_play()
    
    def _pause(self):
        """Pause playback."""
        self.is_playing = False
        self.play_btn.configure(text="▶ Play")
        if self.on_pause:
            self.on_pause()
    
    def _on_reset(self):
        """Handle reset button press."""
        self._pause()
        self.current_bar = 0
        self.update_progress(0, self.total_bars, None)
        if self.on_reset:
            self.on_reset()
    
    def _on_speed_change(self, value):
        """Handle speed slider change."""
        speed = float(value)
        self.speed_label.configure(text=f"{speed:.1f} bars/sec")
        if self.on_speed_change:
            self.on_speed_change(speed)
    
    def update_progress(self, current: int, total: int, date_str: Optional[str]):
        """
        Update progress display.
        
        Args:
            current: Current bar index.
            total: Total number of bars.
            date_str: Current date/time string.
        """
        self.current_bar = current
        self.total_bars = total
        
        self.progress_label.configure(text=f"Bar: {current:,} / {total:,}")
        
        if total > 0:
            progress = (current / total) * 100
            self.progress_bar['value'] = progress
        
        if date_str:
            self.date_label.configure(text=f"Date: {date_str}")
    
    def set_total_bars(self, total: int):
        """Set total number of bars."""
        self.total_bars = total
        self.progress_bar['maximum'] = 100
    
    def get_speed(self) -> float:
        """Get current playback speed."""
        return self.speed_var.get()
    
    def set_speed(self, speed: float):
        """Set playback speed."""
        self.speed_var.set(speed)
        self.speed_label.configure(text=f"{speed:.1f} bars/sec")
    
    def stop(self):
        """Stop playback and update UI."""
        self._pause()


if __name__ == "__main__":
    # Test the control panel
    root = tk.Tk()
    root.title("Control Panel Test")
    root.geometry("800x100")
    root.configure(bg=config.ui.bg_color)
    
    def on_play():
        print("Play pressed")
    
    def on_pause():
        print("Pause pressed")
    
    def on_reset():
        print("Reset pressed")
    
    def on_speed(speed):
        print(f"Speed changed to: {speed:.1f}")
    
    panel = ControlPanel(
        root,
        on_play=on_play,
        on_pause=on_pause,
        on_reset=on_reset,
        on_speed_change=on_speed
    )
    panel.pack(fill=tk.X, expand=True)
    
    # Set test progress
    panel.set_total_bars(221284)
    panel.update_progress(50000, 221284, "2018-03-15 10:30:00")
    
    root.mainloop()
