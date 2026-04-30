import numpy as np
import matplotlib.pyplot as plt

# Define the size of the automaton grid
width, height = 30, 66  # Size of the automaton grid
pattern_size = 3  # Size of each pattern

# Define the patterns for each state (3x3 binary arrays)
patterns = {
    0: np.array([[0, 0, 0], [0, 0, 0], [0, 0, 0]]),  # Empty
    1: np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]]),  
    2: np.array([[0, 0, 0], [1, 0, 1], [0, 1, 0]]),  
    3: np.array([[0, 0, 0], [0, 0, 0], [1, 0, 1]]),  
    4: np.array([[0, 1, 0], [0, 1, 0], [1, 1, 1]]),  
    5: np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]),  # Box
    6: np.array([[0, 1, 0], [1, 1, 1], [1, 1, 1]]),  # Box 2
    7: np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]),  # Box 3
    8: np.array([[0, 1, 1], [0, 1, 1], [0, 0, 1]]), # tri
    9: np.array([[0, 0, 1], [1, 0, 1], [0, 0, 1]]), # line v
    10: np.array([[1, 0, 0], [0, 0, 0], [1, 1, 1]]), # line h

}

# Function to expand the grid into the patterned output
def render_grid(grid):
    rendered = np.zeros((height * pattern_size, width * pattern_size), dtype=int)
    for y in range(height):
        for x in range(width):
            pattern = patterns[grid[y, x]]
            start_y, start_x = y * pattern_size, x * pattern_size
            rendered[start_y:start_y + pattern_size, start_x:start_x + pattern_size] = pattern
    return rendered

def init_grid():
    # Initialize the grid with random states
    grid = np.random.randint(0, 4, (height, width), dtype=int)
    grid[4:35, 1:width-5] = 9
    grid[0:4, 1:width-8] = 3
    # add borders 
    grid[0:width,height-2:height] = 10
    # add some modules
    grid[5:7, 15:21] = np.random.randint(6,10, (2, 6), dtype=int)
    grid[10:12, 15:21] = np.random.randint(3,7, (2, 6), dtype=int)
    grid[20:22, 15:21] = np.random.randint(4,7, (2, 6), dtype=int)
    grid[30:32, 15:21] = np.random.randint(3,7, (2, 6), dtype=int)
    grid[40:42, 15:21] = np.random.randint(4,7, (2, 6), dtype=int)
    grid[50:52, 15:21] = np.random.randint(3,7, (2, 6), dtype=int)
    grid[60:62, 15:21] = np.random.randint(4,7, (2, 6), dtype=int)

    # grid[14:50,15] = 8
    # grid[40:45,20:40] = 4
    grid[0:height, width-2] = 6 # right side bus
    grid[0:height, 0] = 10 #   bus
    grid[0:height, 10] = 10 #   bus
    grid[0:height, 20] = 10 #   bus

    grid[10, 0:15] = 1 #   split hoz
    grid[20, 0:15] = 1 #   split hoz
    grid[35, 0:15] = 1 #   split hoz


    grid[10:31,5:15] = 1
    grid[15:21,9:11] = np.random.randint(4,7, (6, 2), dtype=int)# 1 #box
    grid[10:31,15] = 10 #box heighlight
    #bottom border
    grid[height-1, 0:width-1] = 8
    # top border
    grid[0, 5:10] = 4
    grid[0, 11:14] = 5
    return grid


# render_grid(grid)
# rendered_grid = render_grid(grid)

# # Display the rendered grid
# plt.figure(figsize=(10, 10))
# plt.imshow(rendered_grid, cmap='binary')

# Define a function for the automaton's rules
def apply_rules(grid):
    new_grid = np.copy(grid)
    for y in range(height):
        for x in range(width):
            # Count the neighbors in each state
            # neighbors = [
            #     grid[(y + dy) % height, (x + dx) % width]
            #     for dy in [-1, 0, 1]
            #     for dx in [-1, 0, 1]
            #     if not (dy == 0 and dx == 0)
            # ]
            neighbors = [
                grid[(y - 1) % height, x],  # Top
                grid[(y - 2) % height, x],  # Top - 1
                grid[(y + 1) % height, x],  # Bottom
                grid[y, (x - 1) % width],   # Left
                grid[y, (x + 1) % width]    # Right
]
            counts = {state: neighbors.count(state) for state in range(4)}

            if counts[(grid[y, x] + 1) % 4] >= 2:  # If 3 or more neighbors are in the next state
                new_state = (grid[y, x] + 1) % 9
            else:
                new_state = grid[y, x]
            

            new_grid[y, x] = new_state

            # # place constants over the top
            # new_grid[0:height, 6:7] = 9
            # new_grid[0:height, 25:27] = 9
            # new_grid[0:height, 30:31] = 9

            # new_grid[10:12, 0:width] = 10

    return new_grid



# Simulate the automaton and render the result
grid_list = []
for _ in range(4):
    grid = init_grid()
    for _ in range(22):  # Number of steps
        grid = apply_rules(grid)

    # place constants over the top
        grid[0:height, width-1] = 9

    grid_list.append(grid)
# grid[0:height, 25:27] = 9
# grid[0:height, 30:31] = 9

# grid[10:11, 0:25] = 10 #-- need a metter method to do single pixel lines to form channels


rendered_grid = render_grid(grid_list[0])
rendered_grid1 = render_grid(grid_list[2])
rendered_grid2 = render_grid(grid_list[1])
rendered_grid3 = render_grid(grid_list[3])

#tile it on a bigger plot
cell_width = width*pattern_size
cell_height =  height*pattern_size
super_grid = np.zeros((cell_height*2, cell_width*2), dtype=int)

super_grid[0:cell_height, 0:cell_width] = rendered_grid1

super_grid[cell_height:, 0:cell_width] = rendered_grid
super_grid[0:cell_height, cell_width:] = rendered_grid3
super_grid[cell_height:, cell_width:] = rendered_grid2

# Display the rendered grid
plt.figure(figsize=(10, 10))
plt.imshow(super_grid, cmap='binary')
plt.axis('off')
plt.show()
