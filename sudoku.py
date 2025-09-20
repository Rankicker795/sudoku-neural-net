import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
import time

# --- 1. Configuration and Hyperparameters ---
# Device configuration (use GPU if available, otherwise CPU)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# Hyperparameters
FILE_PATH = '/Users/rallen/.cache/kagglehub/datasets/rohanrao/sudoku/versions/1/sudoku.csv' # Assumes the Kaggle CSV is in the same directory
NUM_PUZZLES_TO_USE = 5_000_000 # Use a subset for faster training/demonstration. Max is ~9M.
TRAIN_RATIO = 0.8
BATCH_SIZE = 1_024
EPOCHS = 5
LEARNING_RATE = 0.001


# --- 2. Data Loading and Preprocessing ---

def load_and_prepare_data(file_path, num_samples):
    """Loads, parses, and preprocesses the Sudoku data from the CSV."""
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path, nrows=num_samples)

    # Convert the string representations of puzzles and solutions into NumPy arrays
    puzzles = df['puzzle'].values
    solutions = df['solution'].values

    # Input (X): Puzzles. Normalize to be between 0 and 1. '0' for empty cells.
    # Shape: (num_samples, 81)
    X = np.array([np.array(list(q)).astype(int) for q in puzzles], dtype=np.float32)
    X /= 9.0 # Normalization

    # Output (Y): Solutions. Convert digits 1-9 to class indices 0-8.
    # Shape: (num_samples, 81)
    Y = np.array([np.array(list(s)).astype(int) for s in solutions], dtype=np.int64)
    Y -= 1 # Convert to 0-8 indices
    
    print("Data loaded and preprocessed.")
    return X, Y

# --- 3. PyTorch Dataset Class ---

class SudokuDataset(Dataset):
    """Custom PyTorch Dataset for Sudoku puzzles."""
    def __init__(self, puzzles, solutions):
        self.puzzles = torch.tensor(puzzles, dtype=torch.float32)
        self.solutions = torch.tensor(solutions, dtype=torch.long)

    def __len__(self):
        return len(self.puzzles)

    def __getitem__(self, idx):
        return self.puzzles[idx], self.solutions[idx]

# --- 4. MLP Model Architecture ---

class SudokuSolverMLP(nn.Module):
    """A Multi-Layer Perceptron model to solve Sudoku puzzles."""
    def __init__(self):
        super(SudokuSolverMLP, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(81, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 81 * 9) # Output layer: 81 cells, 9 possible digits
        )

    def forward(self, x):
        x = self.model(x)
        # Reshape the output to (batch_size, 81, 9)
        # This gives us logit scores for each of the 9 classes for each of the 81 cells.
        return x.view(-1, 81, 9)

# --- 5. Training and Evaluation Functions ---

def train_model(model, train_loader, criterion, optimizer, epoch):
    """The main training loop for one epoch."""
    model.train()  # Set the model to training mode
    total_loss = 0
    start_time = time.time()
    
    for batch_idx, (puzzles, solutions) in enumerate(train_loader):
        puzzles, solutions = puzzles.to(DEVICE), solutions.to(DEVICE)
        
        optimizer.zero_grad()
        
        outputs = model(puzzles)
        
        # CrossEntropyLoss expects (N, C, ...) for output and (N, ...) for target.
        # Our output is (batch, 81, 9), and target is (batch, 81).
        # We need to permute the output to (batch, 9, 81) to match.
        loss = criterion(outputs.permute(0, 2, 1), solutions)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader)
    elapsed_time = time.time() - start_time
    print(f'Epoch {epoch+1}/{EPOCHS} | Train Loss: {avg_loss:.4f} | Time: {elapsed_time:.2f}s')


def evaluate_model(model, val_loader, criterion):
    """Evaluates the model on the validation dataset."""
    model.eval()  # Set the model to evaluation mode
    total_loss = 0
    correct_cells = 0
    total_cells = 0

    with torch.no_grad(): # No need to calculate gradients during evaluation
        for puzzles, solutions in val_loader:
            puzzles, solutions = puzzles.to(DEVICE), solutions.to(DEVICE)
            
            outputs = model(puzzles)
            loss = criterion(outputs.permute(0, 2, 1), solutions)
            total_loss += loss.item()
            
            # Calculate accuracy
            _, predicted = torch.max(outputs, 2) # Get the index of the max log-probability
            correct_cells += (predicted == solutions).sum().item()
            total_cells += solutions.numel() # Total number of cells in the batch

    avg_loss = total_loss / len(val_loader)
    accuracy = 100 * correct_cells / total_cells
    print(f'Validation Loss: {avg_loss:.4f} | Cell Accuracy: {accuracy:.2f}%')


# --- 6. Helper Function for Solving a Single Puzzle ---

def solve_sudoku(model, puzzle_str):
    """Takes a puzzle string, solves it with the model, and prints the result."""
    model.eval()
    
    # Prepare the input puzzle
    puzzle_np = np.array(list(puzzle_str)).astype(int).reshape(1, 81)
    puzzle_normalized = puzzle_np / 9.0
    puzzle_tensor = torch.tensor(puzzle_normalized, dtype=torch.float32).to(DEVICE)

    # Get the model's prediction
    with torch.no_grad():
        output = model(puzzle_tensor)
        _, predicted_indices = torch.max(output, 2)
    
    # Convert predictions back to a human-readable format (1-9)
    solution = predicted_indices.cpu().numpy().reshape(81) + 1
    
    # Fill in the solution only for the empty cells of the original puzzle
    solved_puzzle = puzzle_np.flatten()
    empty_cells_mask = (solved_puzzle == 0)
    solved_puzzle[empty_cells_mask] = solution[empty_cells_mask]

    print("\n--- Puzzle ---")
    print_grid(puzzle_np)
    print("\n--- Solved ---")
    print_grid(solved_puzzle)


def print_grid(grid):
    """Prints an 81-element array as a 9x9 Sudoku grid."""
    grid = grid.reshape(9, 9)
    for i in range(9):
        if i % 3 == 0 and i != 0:
            print("- - - - - - - - - - -")
        for j in range(9):
            if j % 3 == 0 and j != 0:
                print("| ", end="")
            print(str(grid[i, j]).replace('0', '.'), end=" ")
        print()

# --- 7. Main Execution ---

if __name__ == "__main__":
    # Load and prepare data
    X, Y = load_and_prepare_data(FILE_PATH, NUM_PUZZLES_TO_USE)
    full_dataset = SudokuDataset(X, Y)

    # Split into training and validation sets
    train_size = int(TRAIN_RATIO * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # Create DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    # Initialize model, loss, and optimizer
    model = SudokuSolverMLP().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training and validation loop
    for epoch in range(EPOCHS):
        train_model(model, train_loader, criterion, optimizer, epoch)
        evaluate_model(model, val_loader, criterion)
        
    print("\nTraining finished.")

    # Example usage: solve a sample puzzle
    # This puzzle is from the easy category
    sample_puzzle = "003020600900305001001806400008102900700000008006708200002609500800203009005010300"
    solve_sudoku(model, sample_puzzle)

