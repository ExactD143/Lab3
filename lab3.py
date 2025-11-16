import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import tkinter as tk
from tkinter import ttk
import json
import os
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import sys 
# Додайте sys для коректного виходу при помилці завантаження даних

# --- 🧠 CNN МОДЕЛЬ НЕЙРОМЕРЕЖІ (Замість HammingNetworkModel) ---
class CNNModel(nn.Module):
    """Згорткова Нейромережа (CNN) для розпізнавання патернів 5x5. 
    Стійка до зміщень завдяки Max Pooling."""
    
    def __init__(self, input_size, num_classes):
        super(CNNModel, self).__init__()
        # 5x5 вхід: 1 канал (ч/б)
        
        # 1. Згортковий шар: Вивчаємо локальні ознаки (лінії, кути)
        # Вхід: 1x5x5. Вихід: 8x4x4 (ядро 2x2, без паддінгу)
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=8, kernel_size=2, stride=1, padding=0)
        self.relu1 = nn.ReLU()
        
        # 2. Max Pooling: Зменшення розмірності та надання стійкості до зміщень
        # Вхід: 8x4x4. Вихід: 8x2x2
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        
        # 3. Вирівнювання (Flatten): 8 * 2 * 2 = 32 входи
        
        # 4. Повністю зв'язані шари
        self.fc1 = nn.Linear(8 * 2 * 2, 16) # 32 -> 16
        self.dropout = nn.Dropout(0.25)     # Запобігання перенавчанню
        self.fc2 = nn.Linear(16, num_classes)
        self.softmax = nn.Softmax(dim=1)
        
    def forward(self, x):
        # x має бути 1x25 (flattened), перетворюємо на 1x1x5x5 для CNN
        x = x.view(-1, 1, 5, 5) 
        
        x = self.relu1(self.conv1(x))
        x = self.pool(x)
        
        # Вирівнюємо для FC шарів
        x = x.view(x.size(0), -1) # Розмір x.size(0) x 32
        
        x = self.relu1(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.softmax(x)
        return x


class HammingNetwork:
    """Обгортка для CNN-мережі для розпізнавання букв М, І, Ш, А (5x5)"""
    
    def __init__(self, data_file='training_data_misha_5x5.json'):
        self.grid_size = 5
        self.input_size = 25
        self.data_file = data_file
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Використовується пристрій: {self.device}")
        
        self.X_train, self.y_train, self.letters = self._load_training_data()
        
        # Використовуємо CNNModel замість старої HammingNetworkModel
        self.model = CNNModel(self.input_size, len(self.letters)).to(self.device)
        
        self.history = self._train_network()

    def _load_training_data(self):
        """Завантаження навчальних даних з JSON-файлу"""
        
        if not os.path.exists(self.data_file):
            print(f"\nПОМИЛКА: Файл навчальних даних '{self.data_file}' не знайдено.")
            print("Будь ласка, створіть цей файл у форматі JSON (див. приклад нижче) і помістіть його в папку зі скриптом.")
            sys.exit(1)

        print(f"Завантаження навчальних даних з '{self.data_file}'...")
        try:
            with open(self.data_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError:
            print(f"ПОМИЛКА: Некоректний формат JSON у файлі '{self.data_file}'.")
            sys.exit(1)
            
        X_train = np.array(data['X_train'], dtype=np.float32)
        y_train = np.array(data['y_train'], dtype=np.int64)
        letters = data['letters']
        
        print(f"Завантажено {len(X_train)} прикладів для букв: {', '.join(letters)}")
        
        if X_train.shape[1] != self.input_size:
             print(f"ПОМИЛКА: Розмір даних ({X_train.shape[1]}) не відповідає розміру сітки ({self.input_size}).")
             sys.exit(1)
            
        return X_train, y_train, letters
    
    def _train_network(self):
        """Навчання CNN-мережі"""
        print("Навчання CNN-мережі...")
        
        X_train = torch.FloatTensor(self.X_train).to(self.device)
        y_train = torch.LongTensor(self.y_train).to(self.device)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=0.001) # Адаптовано LR для CNN
        
        history = {'accuracy': [], 'val_accuracy': [], 'loss': [], 'val_loss': []}
        
        dataset_size = len(X_train)
        if dataset_size < 10:
            print("Недостатньо даних для навчання. Потрібно мінімум 10 прикладів.")
            return history
            
        indices = torch.randperm(dataset_size)
        split = max(1, int(0.8 * dataset_size))
        
        train_indices = indices[:split]
        val_indices = indices[split:]
        
        X_train_split = X_train[train_indices]
        y_train_split = y_train[train_indices]
        X_val = X_train[val_indices]
        y_val = y_train[val_indices]
        
        epochs = 250 # Збільшено епохи для кращої збіжності CNN
        batch_size = 32
        
        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0
            correct = 0
            total = 0
            num_batches = (len(X_train_split) + batch_size - 1) // batch_size
            
            # ... (Логіка навчання в циклі по батчах) ...
            for i in range(num_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(X_train_split))
                
                batch_X = X_train_split[start_idx:end_idx]
                batch_y = y_train_split[start_idx:end_idx]
                
                optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += batch_y.size(0)
                correct += (predicted == batch_y).sum().item()
            
            train_acc = correct / total if total > 0 else 0
            avg_loss = epoch_loss / num_batches if num_batches > 0 else 0
            
            self.model.eval()
            with torch.no_grad():
                val_outputs = self.model(X_val)
                val_loss = criterion(val_outputs, y_val)
                _, val_predicted = torch.max(val_outputs, 1)
                val_acc = (val_predicted == y_val).float().mean().item()
            
            history['accuracy'].append(train_acc)
            history['val_accuracy'].append(val_acc)
            history['loss'].append(avg_loss)
            history['val_loss'].append(val_loss.item())
            
            if (epoch + 1) % 50 == 0:
                print(f"Епоха {epoch+1}/{epochs} - Loss: {avg_loss:.4f}, Acc: {train_acc:.4f}, Val_Acc: {val_acc:.4f}")
        
        print("Навчання завершено!")
        return history
    
    def recognize(self, grid):
        """Розпізнавання намальованої букви"""
        self.model.eval()
        # Вхід для CNN має бути 1x25, потім модель перетворює його на 1x1x5x5
        input_data = torch.FloatTensor(np.array(grid).flatten()).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            predictions = self.model(input_data)[0].cpu().numpy()
        
        return predictions


# --- 🖥️ ГРАФІЧНИЙ ІНТЕРФЕЙС (Залишається незмінним) ---
class DrawingApp:
    """Графічний інтерфейс для малювання та розпізнавання букв"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("CNN Розпізнавання МІША - Стійкість до Зміщень (5x5)")
        self.root.geometry("850x650") 
        self.root.configure(bg='#f5f5f5') 
        
        self.grid_size = 5           
        self.cell_size = 80          
        self.canvas_size = self.cell_size * self.grid_size
        self.grid = [[0 for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        
        # Ініціалізація мережі CNN
        self.network = HammingNetwork(data_file='training_data_misha_5x5.json')
        
        self._create_ui()
    
    # ... (Усі допоміжні методи _create_ui, _draw_grid, _get_cell, _fill_cell, _on_click, _on_drag, _clear_canvas, _recognize_pattern, _create_plots, _update_recognition_plot, run залишаються без змін, оскільки вони коректно взаємодіють з оновленим класом HammingNetwork) ...
    def _create_ui(self):
        """Створення інтерфейсу користувача"""
        main_frame = tk.Frame(self.root, bg='#f5f5f5')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        left_frame = tk.Frame(main_frame, bg='white', relief=tk.RAISED, borderwidth=1, padx=10, pady=10)
        left_frame.pack(side=tk.LEFT, padx=5, pady=5)
        
        title_label = tk.Label(left_frame, text="Малюйте букву (5x5)", 
                               font=("Arial", 16, "bold"), bg='white', fg='#212121')
        title_label.pack(pady=10)
        
        instructions = tk.Label(left_frame, 
                               text="ЛКМ: Малювати, ПКМ: Стирати",
                               font=("Arial", 10), bg='white', fg='#616161')
        instructions.pack(pady=5)
        
        # Canvas для малювання
        self.canvas = tk.Canvas(left_frame, width=self.canvas_size, height=self.canvas_size,
                                bg='white', cursor='crosshair', highlightthickness=1,
                                highlightbackground='#9e9e9e')
        self.canvas.pack(padx=10, pady=10)
        
        self._draw_grid()
        
        self.canvas.bind('<Button-1>', self._on_left_click)
        self.canvas.bind('<B1-Motion>', self._on_left_drag)
        self.canvas.bind('<Button-3>', self._on_right_click)
        self.canvas.bind('<B3-Motion>', self._on_right_drag)
        
        clear_btn = tk.Button(left_frame, text="Очистити", command=self._clear_canvas,
                             font=("Arial", 12, "bold"), bg='#d32f2f', fg='white', 
                             activebackground='#b71c1c', padx=15, pady=5, cursor='hand2', relief=tk.FLAT)
        clear_btn.pack(pady=10)
        
        # Права панель (Результати та графіки)
        right_frame = tk.Frame(main_frame, bg='#f5f5f5', padx=5, pady=5)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Результати розпізнавання
        result_frame = tk.Frame(right_frame, bg='white', relief=tk.GROOVE, borderwidth=1)
        result_frame.pack(fill=tk.X, padx=5, pady=5)
        
        result_title = tk.Label(result_frame, text="Результати розпізнавання",
                               font=("Arial", 14, "bold"), bg='white', fg='#212121')
        result_title.pack(pady=8)
        
        self.result_label1 = tk.Label(result_frame, text="1. --- (0.0%)",
                                      font=("Arial", 20, "bold"), bg='#4caf50', fg='white', 
                                      padx=15, pady=10, relief=tk.RAISED)
        self.result_label1.pack(pady=5, padx=10, fill=tk.X)
        
        self.result_label2 = tk.Label(result_frame, text="2. --- (0.0%)",
                                      font=("Arial", 14), bg='#ffb300', fg='#212121', 
                                      padx=15, pady=8, relief=tk.FLAT)
        self.result_label2.pack(pady=5, padx=10, fill=tk.X)
        
        # Інформаційна панель
        info_frame = tk.Frame(right_frame, bg='#e0e0e0', relief=tk.FLAT, borderwidth=1)
        info_frame.pack(fill=tk.X, padx=5, pady=5)
        
        info_text = f"Навчено на {len(self.network.X_train)} прикладах ({self.grid_size}x{self.grid_size})\nТочність валідації: {self.network.history['val_accuracy'][-1]*100:.1f}%\nПристрій: {self.network.device}\nМодель: CNN (Стійка до зміщень)"
        info_label = tk.Label(info_frame, text=info_text, font=("Arial", 10),
                             bg='#e0e0e0', fg='#212121', justify=tk.LEFT, padx=10, pady=5)
        info_label.pack(pady=5, padx=5)
        
        self._create_plots(right_frame)

    def _draw_grid(self):
        """Малювання сітки на canvas"""
        for i in range(self.grid_size + 1):
            self.canvas.create_line(0, i * self.cell_size, self.canvas_size, i * self.cell_size,
                                   fill='#e0e0e0', width=1)
            self.canvas.create_line(i * self.cell_size, 0, i * self.cell_size, self.canvas_size,
                                   fill='#e0e0e0', width=1)
    
    def _get_cell(self, event):
        x = event.x // self.cell_size
        y = event.y // self.cell_size
        if 0 <= x < self.grid_size and 0 <= y < self.grid_size:
            return x, y
        return None, None
    
    def _fill_cell(self, x, y, color):
        x1, y1 = x * self.cell_size + 1, y * self.cell_size + 1
        x2, y2 = (x + 1) * self.cell_size, (y + 1) * self.cell_size
        self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline='')
        self._draw_grid()

    def _on_left_click(self, event):
        x, y = self._get_cell(event)
        if x is not None:
            self.grid[y][x] = 1
            self._fill_cell(x, y, 'black')
            self._recognize_pattern()
    
    def _on_left_drag(self, event):
        self._on_left_click(event)
    
    def _on_right_click(self, event):
        x, y = self._get_cell(event)
        if x is not None:
            self.grid[y][x] = 0
            self._fill_cell(x, y, 'white')
            self._recognize_pattern()
    
    def _on_right_drag(self, event):
        self._on_right_click(event)

    def _clear_canvas(self):
        self.grid = [[0 for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        self.canvas.delete('all')
        self._draw_grid()
        self.result_label1.config(text="1. --- (0.0%)", bg='#e0e0e0', fg='#212121')
        self.result_label2.config(text="2. --- (0.0%)", bg='#bdbdbd', fg='#212121')
        self._update_recognition_plot(None)
    
    def _recognize_pattern(self):
        predictions = self.network.recognize(self.grid)
        
        sorted_indices = np.argsort(predictions)[::-1]
        
        letter1 = self.network.letters[sorted_indices[0]]
        conf1 = predictions[sorted_indices[0]] * 100
        
        letter2 = self.network.letters[sorted_indices[1]]
        conf2 = predictions[sorted_indices[1]] * 100
        
        self.result_label1.config(text=f"1. {letter1} ({conf1:.1f}%)", 
                                  bg='#4caf50' if conf1 > 50 else '#ff9800', 
                                  fg='white' if conf1 > 50 else '#212121')
        self.result_label2.config(text=f"2. {letter2} ({conf2:.1f}%)", bg='#ffb300', fg='#212121')
        
        self._update_recognition_plot(predictions)

    def _create_plots(self, parent):
        """Створення графіків"""
        plot_frame = tk.Frame(parent, bg='#f5f5f5')
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.fig = Figure(figsize=(7, 6), facecolor='#f5f5f5')
        
        self.ax1 = self.fig.add_subplot(2, 2, 1, facecolor='white')
        self.ax2 = self.fig.add_subplot(2, 2, 2, facecolor='white')
        self.ax3 = self.fig.add_subplot(2, 2, 3, facecolor='white')
        self.ax4 = self.fig.add_subplot(2, 2, 4, facecolor='white')
        
        def style_ax(ax, title, ylabel, xlabel='Епоха'):
            ax.set_title(title, color='#212121', fontweight='bold', fontsize=10)
            ax.set_xlabel(xlabel, color='#616161', fontsize=8)
            ax.set_ylabel(ylabel, color='#616161', fontsize=8)
            ax.tick_params(colors='#424242', labelsize=7)
            ax.spines['right'].set_visible(False)
            ax.spines['top'].set_visible(False)
            ax.grid(True, alpha=0.3, color='#9e9e9e', linestyle='--')
            
        epochs = range(1, len(self.network.history['loss']) + 1)
        self.ax1.plot(epochs, self.network.history['loss'], color='#d32f2f', linestyle='-', label='Train Loss', linewidth=2)
        self.ax1.plot(epochs, self.network.history['val_loss'], color='#1976d2', linestyle='-', label='Val Loss', linewidth=2)
        style_ax(self.ax1, 'Втрати при навчанні', 'Loss')
        self.ax1.legend(facecolor='white', edgecolor='#424242', labelcolor='#212121', fontsize=8)
        
        self.ax2.plot(epochs, self.network.history['accuracy'], color='#4caf50', linestyle='-', label='Train Acc', linewidth=2)
        self.ax2.plot(epochs, self.network.history['val_accuracy'], color='#7b1fa2', linestyle='-', label='Val Acc', linewidth=2)
        style_ax(self.ax2, 'Точність навчання', 'Accuracy')
        self.ax2.legend(facecolor='white', edgecolor='#424242', labelcolor='#212121', fontsize=8)
        
        final_train = self.network.history['accuracy'][-1] * 100
        final_val = self.network.history['val_accuracy'][-1] * 100
        bars = self.ax3.bar(['Навчання', 'Валідація'], [final_train, final_val], 
                           color=['#4caf50', '#1976d2'], edgecolor='#212121', linewidth=1.5)
        style_ax(self.ax3, 'Фінальна точність', 'Accuracy (%)', xlabel='')
        self.ax3.set_ylim([0, 100])
        for bar in bars:
            height = bar.get_height()
            self.ax3.text(bar.get_x() + bar.get_width()/2., height,
                         f'{height:.1f}%', ha='center', va='bottom', 
                         color='#212121', fontweight='bold', fontsize=9)
        
        style_ax(self.ax4, 'Поточні передбачення', 'Впевненість (%)', xlabel='Буква')
        self.ax4.text(0.5, 0.5, 'Намалюйте букву', ha='center', va='center',
                     color='#616161', fontsize=11, transform=self.ax4.transAxes)
        self.ax4.set_ylim([0, 100])
        
        self.fig.tight_layout(pad=2.0)
        
        self.canvas_plot = FigureCanvasTkAgg(self.fig, plot_frame)
        self.canvas_plot.draw()
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def _update_recognition_plot(self, predictions):
        """Оновлення графіка розпізнавання"""
        self.ax4.clear()
        
        self.ax4.set_title('Поточні передбачення', color='#212121', fontweight='bold', fontsize=10)
        self.ax4.set_ylabel('Впевненість (%)', color='#616161', fontsize=8)
        self.ax4.tick_params(colors='#424242', labelsize=7)
        self.ax4.set_ylim([0, 100])
        self.ax4.spines['right'].set_visible(False)
        self.ax4.spines['top'].set_visible(False)
        self.ax4.grid(True, axis='y', alpha=0.3, color='#9e9e9e', linestyle='--')
        
        if predictions is not None:
            confidences = predictions * 100
            colors = ['#4caf50' if i == np.argmax(predictions) else '#757575'
                     for i in range(len(self.network.letters))]
            bars = self.ax4.bar(self.network.letters, confidences, color=colors, 
                               edgecolor='#212121', linewidth=1.5)
            
            for bar in bars:
                height = bar.get_height()
                self.ax4.text(bar.get_x() + bar.get_width()/2., height,
                            f'{height:.1f}%', ha='center', va='bottom',
                            color='#212121', fontweight='bold', fontsize=8)
        else:
            self.ax4.text(0.5, 0.5, 'Намалюйте букву', ha='center', va='center',
                         color='#616161', fontsize=11, transform=self.ax4.transAxes)
        
        self.canvas_plot.draw()
    
    def run(self):
        self.root.mainloop()

if __name__ == '__main__':
    app = DrawingApp()
    app.run()