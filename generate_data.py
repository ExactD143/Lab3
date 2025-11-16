# generate_data_5x5_v2.py
import numpy as np
import json

def generate_training_data_5x5_v2():
    """Генерує 100 варіантів кожної букви для сітки 5x5 з агресивними трансформаціями (зсув, нахил, шум)."""
    
    GRID_SIZE = 5
    
    # Базові шаблони (центрировані в 5x5, але можуть бути меншими)
    base_patterns = {
        # М
        'М_standard': np.array([[1,0,1,0,1], [1,1,1,1,1], [1,0,1,0,1], [1,0,1,0,1], [1,0,1,0,1]]),
        'М_simplified': np.array([[1,1,1], [1,0,1], [1,0,1]]), # 3x3
        # І
        'І_vertical': np.array([[0,0,1,0,0], [0,0,1,0,0], [0,0,1,0,0], [0,0,1,0,0], [0,0,1,0,0]]),
        'І_dot_style': np.array([[0,1,0], [0,0,0], [0,1,0], [0,1,0]]), # 4x3
        # Ш
        'Ш_full': np.array([[1,0,1,0,1], [1,0,1,0,1], [1,0,1,0,1], [1,0,1,0,1], [1,1,1,1,1]]),
        'Ш_narrow': np.array([[1,1,1], [1,0,1], [1,0,1], [1,0,1], [1,1,1]]), # 5x3
        # А
        'А_standard': np.array([[0,1,1,1,0], [1,0,0,0,1], [1,1,1,1,1], [1,0,0,0,1], [1,0,0,0,1]]),
        'А_curved': np.array([[0,1,0], [1,0,1], [1,1,1], [0,0,1]]), # 4x3 (як мала 'а')
    }
    
    letter_map = {
        'М': ['М_standard', 'М_simplified'], 
        'І': ['І_vertical', 'І_dot_style'], 
        'Ш': ['Ш_full', 'Ш_narrow'], 
        'А': ['А_standard', 'А_curved']
    }
    
    def place_pattern_with_random_shift(pattern):
        """Розміщує шаблон випадковим чином на сітці 5x5, забезпечуючи максимальний зсув."""
        h, w = pattern.shape
        grid = np.zeros((GRID_SIZE, GRID_SIZE))
        
        max_start_y = GRID_SIZE - h
        max_start_x = GRID_SIZE - w
        
        # Випадковий зсув у межах, де може поміститися шаблон
        start_y = np.random.randint(0, max_start_y + 1) if max_start_y >= 0 else 0
        start_x = np.random.randint(0, max_start_x + 1) if max_start_x >= 0 else 0
        
        # Обрізання, якщо шаблон більший за сітку (для безпеки)
        end_y = min(start_y + h, GRID_SIZE)
        end_x = min(start_x + w, GRID_SIZE)
        
        pattern_slice = pattern[:end_y-start_y, :end_x-start_x]
        grid[start_y:end_y, start_x:end_x] = pattern_slice
        return grid.astype(float)


    def apply_aggressive_transformations(grid, noise_level=0.4, dropout_rate=0.2, max_shear=0.5):
        """Застосовує сильні трансформації (шум, дропаут, сильний нахил)."""
        transformed = grid.copy()
        
        # 1. Додавання шуму (Noise) - Сильний шум
        noise = np.random.random((GRID_SIZE, GRID_SIZE)) * noise_level
        transformed = np.clip(transformed + noise, 0, 1)
        
        # 2. Випадкове видалення пікселів (Dropout)
        mask = np.random.random((GRID_SIZE, GRID_SIZE)) > dropout_rate
        transformed = transformed * mask
        
        # 3. Нахил (Shear) - Сильний нахил
        if np.random.random() < 0.6: # 60% ймовірності нахилу
            shear_factor = np.random.uniform(-max_shear, max_shear)
            for row in range(GRID_SIZE):
                # Зсув залежить від row, що дає ефект нахилу
                shift = int(np.round((row - GRID_SIZE/2) * shear_factor))
                
                # Перекочування рядка (shift)
                transformed[row] = np.roll(transformed[row], shift)
        
        # 4. Бінаризація
        return np.where(transformed > 0.5, 1.0, 0.0)

    X_train = []
    y_train = []
    
    all_patterns = base_patterns

    for idx, letter in enumerate(sorted(letter_map.keys())): 
        patterns_keys = letter_map[letter]
        
        # Розподіляємо 100 зразків між усіма варіантами
        samples_per_pattern = 100 // len(patterns_keys)
        
        for p_idx, p_key in enumerate(patterns_keys):
            pattern = all_patterns[p_key]
            num_samples = samples_per_pattern
            if p_idx == len(patterns_keys) - 1:
                num_samples += 100 % len(patterns_keys)

            for i in range(num_samples):
                # 1. Розміщення зі зсувом (максимальна свобода)
                shifted_grid = place_pattern_with_random_shift(pattern)
                
                # 2. Агресивні трансформації (шум, дропаут, нахил)
                sample = apply_aggressive_transformations(shifted_grid)
                
                # Додатковий варіант: менш агресивні трансформації (для чистих прикладів)
                if i % 10 == 0:
                    sample = apply_aggressive_transformations(shifted_grid, noise_level=0.1, dropout_rate=0.0, max_shear=0.1)

                X_train.append(sample.flatten())
                y_train.append(idx)
    
    # Конвертація в list для JSON
    X_train = np.array(X_train).tolist()
    y_train = np.array(y_train).tolist()
    
    final_letters = sorted(letter_map.keys())
    
    data = {
        'X_train': X_train,
        'y_train': y_train,
        'letters': final_letters
    }
    
    # Збереження нового файлу
    with open('training_data_misha_5x5_v2.json', 'w', encoding='utf-8') as f:
        json.dump(data, f)
    
    print(f"Дані 5x5 (v2, агресивні трансформації) успішно згенеровано та збережено у 'training_data_misha_5x5_v2.json'.")
    print(f"Загальна кількість прикладів: {len(X_train)}")
    print(f"Порядок букв (індекси): {final_letters}")

if __name__ == '__main__':
    generate_training_data_5x5_v2()