import numpy as np
import matplotlib.pyplot as plt

# Define the size of the automaton grid
width, height = 50, 116  # Size of the automaton grid
pattern_sizex = 5  # Size of each pattern
pattern_sizey = 4  # Size of each pattern

# Define the patterns for each state (3x3 binary arrays)
patterns = {
    # random forms
    0: np.array([[0, 0, 0,0,0], [0, 0, 0,0,0], [0, 0, 0,0,0],[0, 0, 0,0,0]]),  # Empty
    1: np.array([[1, 0, 0,0,0], [1, 0, 0,0,0], [0, 0, 0,0,0],[0, 0, 0,0,0]]),  # top left dot
    2: np.array([[1, 0, 0,0,1], [1, 0, 0,0,1], [0, 0, 0,0,0],[0, 0, 0,0,0]]),  # top left + right dot dot
    3: np.array([[1, 0, 0,0,1], [1, 0, 0,0,1], [1, 0, 0,0,1],[1, 0, 0,0,1]]),  # cnr dots
    4: np.array([[1, 0, 0,0,1], [1, 0, 1,0,1], [1, 0, 1,0,1],[1, 0, 0,0,1]]),  # cnr dots cental dot
    5: np.array([[1, 0, 0,1,1], [1, 0, 1,0,1], [1, 0, 1,0,1],[1, 1, 0,0,1]]),  # cnr dots cental dot reenforced
    6: np.array([[0, 1, 0,1,0], [0, 0, 1,0,0], [0, 1, 0,1,0],[0, 0, 0,0,0]]),  # cross form light
    7: np.array([[0, 1, 0,1,0], [0, 0, 1,0,0], [0, 1, 0,1,0],[0, 0, 1,0,0]]),  # cross form med
    8: np.array([[0, 0, 0,0,0], [1, 0, 1,0,0], [0, 1, 0,0,0],[0, 0, 0,0,0]]),  # odd
    9: np.array([[0, 0, 0,0,0], [0, 0, 0,0,0], [1, 0, 1,0,0],[0, 0, 0,0,0]]),  # odd
    10: np.array([[0, 1, 0,0,0], [0, 1, 0,0,0], [0, 0, 1,0,0],[0, 0, 0,0,0]]), # odd

    11: np.array([[1, 1, 1,0,0], [1, 0, 1,0,0], [1, 1, 1,0,0],[0, 0, 0,0,0]]), # 3x3 box
    12: np.array([[1, 1, 1,0,0], [1, 0, 1,0,0], [1, 0, 1,0,0],[1, 1, 1,0,0]]), # 3x4 box
    13: np.array([[1, 1, 1,1,1], [1, 0, 0,0,1], [1, 0, 0,0,1],[1, 1, 1,1,0]]), # 5x4 box missing bottom cnr
    14: np.array([[1, 1, 1,1,1], [1, 0, 1,0,1], [1, 0, 1,0,1],[1, 1, 1,1,1]]), # 5x4 box midle line
    15: np.array([[0, 0, 1,1,1], [1, 1, 1,0,1], [1, 0, 1,1,1],[1, 1, 1,0,0]]), # 5x4 box midle line distorted

    16: np.array([[1, 0, 0,0,0], [0, 1, 0,0,0], [1, 0, 0,0,0],[0, 1, 0,0,1]]),  # vert 1
    17: np.array([[0, 0, 1,0,0], [0, 0, 1,1,0], [0, 0, 1,1,0],[0, 0, 1,0,0]]),  # vert2

    18: np.array([[1, 1, 1,1,1], [0, 1, 1,1,0], [1, 1, 1,1,1],[0, 1, 1,0,0]]),  # hoz1
    19: np.array([[1, 1, 1,1,1], [0, 0, 0,0,0], [1, 1, 1,1,1],[0, 0, 0,0,0]]),  # hoz2

    20: np.array([[1, 0, 1,0,1], [0, 1, 0,1,0], [1, 0, 1,0,1],[0, 1, 0,1,0]]),  # cross
    21: np.array([[1, 1, 1,1,1], [1, 0, 1,0,1], [1, 1, 1,1,1],[1, 0, 1,0,1]]),  # grid

    22: np.array([[0, 0, 1,1,1], [0, 0, 1,1,1], [0, 1, 1,1,1],[0, 0, 0,0,1]]),  # blob

    # 12: np.array([[0, 1, 0,0,0], [0, 1, 0,0,0], [1, 1, 1,0,0],[0, 0, 0,0,0]]),  
    # 5: np.array([[1, 1, 1,0,0], [1, 0, 1,0,0], [1, 1, 1,0,0],[0, 0, 0,0,0]]),  # Box
    # 6: np.array([[0, 1, 0,0,0], [1, 1, 1,0,0], [1, 1, 1,0,0],[0, 0, 0,0,0]]),  # Box 2
    # 7: np.array([[1, 1, 1,0,0], [1, 0, 1,0,0], [1, 1, 1,0,0],[0, 0, 0,0,0]]),  # Box 3
    # 8: np.array([[0, 1, 1,0,0], [0, 1, 1,0,0], [0, 0, 1,0,0],[0, 0, 0,0,0]]), # tri
    # 9: np.array([[0, 0, 1,0,0], [1, 0, 1,0,0], [0, 0, 1,0,0],[0, 0, 0,0,0]]), # line v
    # 10: np.array([[1, 0, 0,0,0], [0, 0, 0,0,0], [1, 1, 1,0,0],[0, 0, 0,0,0]]), # line h
    # 11: np.array([[0, 1, 0,0,0], [0, 0, 1,0,0], [0, 0, 0,0,0],[0, 0, 0,0,0]]), 

}

# Function to expand the grid into the patterned output
def render_grid(grid):
    rendered = np.zeros((height * pattern_sizey, width * pattern_sizex), dtype=int)
    for y in range(height):
        for x in range(width):
            mod_pat = patterns[0]
            pattern = patterns[grid[y, x]]


            if pattern[0][0] == 1:
                mod = 7
     
            elif pattern[0][4] == 1:
                # mod = 2
                mod = 1
                mod_pat = patterns[10]
                
            elif pattern[1][0] == 1 or pattern[2][0] == 1 or pattern[1][3] == 1:
                # mod = 3
                mod = 2
                mod_pat = patterns[6]
                # print("lv2")
            elif pattern[2][3] == 0:
                # mod = 2
                mod = 3
                mod_pat = patterns[6]
            else:
                mod = 1
            start_y, start_x = y * pattern_sizey, x * pattern_sizex
            rendered[start_y:start_y + pattern_sizey, start_x:start_x + pattern_sizex] = (pattern + mod_pat)*mod
    return rendered

def init_grid():
    # Initialize the grid with random states
    grid = np.random.randint(0, 17, (height, width), dtype=int)
    grid[4:35, 1:width-5] = 11 
    grid[36:50, 1:width-9] = 3 # lower module
    grid[38:43, 1:width-35] = np.random.randint(2,3) # lower module #11 # lower module
    grid[47:50, 1:width-35] = 13 # lower module

    grid[0:4, 10:width-12] = 3 # module 1
    # # add borders 
    grid[0:width,height-2:height] = 10
    # # add some modules
    grid[5:7,   20:26] = np.random.randint(6,16, (2, 6), dtype=int)
    grid[10:12, 20:26] = np.random.randint(3,15, (2, 6), dtype=int)
    grid[20:22, 20:26] = np.random.randint(4,15, (2, 6), dtype=int)
    grid[30:32, 20:26] = np.random.randint(3,16, (2, 6), dtype=int)
    grid[40:42, 20:26] = np.random.randint(4,15, (2, 6), dtype=int)
    grid[50:52, 20:26] = np.random.randint(3,16, (2, 6), dtype=int)

    grid[60:62, 20:26] = np.random.randint(4,16, (2, 6), dtype=int)
    grid[70:72, 20:26] = np.random.randint(4,16, (2, 6), dtype=int)
    grid[80:82, 20:26] = np.random.randint(4,15, (2, 6), dtype=int)

    grid[60:62, 30:36] = np.random.randint(7,15, (2, 6), dtype=int)
    grid[70:72, 30:36] = np.random.randint(8,16, (2, 6), dtype=int)
    grid[80:82, 30:36] = np.random.randint(11,15, (2, 6), dtype=int)

    # grid[14:50,15] = 8
    # grid[40:45,20:40] = 4
    grid[0:height, width-2] = 6 # right side bus
    grid[0:height, 0] = 16 #   bus
    grid[0:height, 10] = 16 #   bus
    grid[0:height, 20] = 17 #   bus
    grid[0:height, 30] = 17 #   bus
    grid[0:height, 40] = 16 #   bus
    grid[0:height, 45] = 16 #   bus

    grid[10, 0:15] = 18 #   split hoz
    grid[20, 0:15] = 19 #   split hoz
    grid[35, 0:15] = 18 #   split hoz
    grid[55, 0:15] = 19 #   split hoz
    grid[65, 0:15] = 18 #   split hoz


    grid[10:31,5:15] = 1
    grid[15:21,9:11] = np.random.randint(4,7, (6, 2), dtype=int)# 1 #box
    grid[10:31,15] = 10 #box heighlight
    #bottom border
    grid[height-1, 0:width-1] = 22
    # top border
    grid[0, 5:10] = 21
    grid[0, 11:14] = 8

#verticl buss
    grid[0:height-2, 25:27] = 9
    grid[0:height, 30:31] = 3
# bottom bus
    grid[87, :] = 21
    grid[88:, :] = 20
    grid[90:94,   10:26] = np.random.randint(4,16, (4, 16), dtype=int)
    grid[90:94,   7:10] = 21
    grid[89:97,   30:41] = 12
    grid[89:97,   41:44] = 19

    grid[10:30,   -1:] = 19
    grid[40:50,   -1:] = 19
    grid[60:72,   -1:] = 19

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
            counts = {state: neighbors.count(state) for state in range(11)}

            if counts[(grid[y, x] + 1) % 4] >= 2:  # If 3 or more neighbors are in the next state
                new_state = (grid[y, x] + 1) % 9
            elif grid[y-1, x] == 10:
                new_state = 10
            # elif grid[y-3, x] == 10:
            #     new_state = (grid[y, x] - 1) % 4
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
animate_grid_list = []
for _ in range(4):
    grid = init_grid()
    individual_grids = []
    for _ in range(10):  # Number of steps
        grid = apply_rules(grid)
        grid[88, :] = 21
        individual_grids.append(grid)

    # place constants over the top
        # grid[0:height, width-1] = 9

    


    grid[10:11, 0:25] = 15 #-- need a metter method to do single pixel lines to form channels\
    # grid[88:, :] = 20 # bottom buss filler
    grid[-1, :] = 21
    grid_list.append(grid)
    animate_grid_list.append

rendered_grid = render_grid(grid_list[0])
rendered_grid1 = render_grid(grid_list[2])
rendered_grid2 = render_grid(grid_list[1])
rendered_grid3 = render_grid(grid_list[3])

#tile it on a bigger plot
cell_width = width*pattern_sizex
cell_height =  height*pattern_sizey

super_grid = np.zeros((cell_height*2, cell_width*2), dtype=int)

super_grid[0:cell_height, 0:cell_width] = rendered_grid1

super_grid[cell_height:, 0:cell_width] = rendered_grid
super_grid[0:cell_height, cell_width:] = rendered_grid3
super_grid[cell_height:, cell_width:] = rendered_grid2

# Display the rendered grid
plt.figure(figsize=(10, 10))
plt.imshow(super_grid)#, cmap='binary')
plt.axis('off')
plt.show()