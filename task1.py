
maze = [[1, 0, 0, 0],
        [1, 1, 0, 1],
        [0, 1, 0, 0],
        [1, 1, 1, 1]]

start = (1, 1)
goal = (4, 4)
moves = [(1, 0), (0, 1), (-1, 0), (0, -1)]

def h(X):
    return abs(X[0] - goal[0]) + abs(X[1] - goal[1])


def search(method):
    OPEN = [start]
    CLOSED = []
    g = {start: 0}
    f = {start: h(start)}
    parent = {start: None}
    iteration = 0

    print('\n', method)
    print('Iteration | X | g | h | f | OPEN | CLOSED')
    print(0, '-', '-', '-', '-', OPEN, CLOSED)

    while len(OPEN) > 0:
        X = OPEN.pop(0)

        iteration = iteration + 1


        if X == goal:
            print(iteration, X, g[X], h(X), g[X] + h(X), 'GOAL FOUND', CLOSED)
            break

        CLOSED.append(X)

        # Generate neighbouring cells
        for dr, dc in moves:
            row = X[0] + dr
            col = X[1] + dc
            Y = (row, col)

            if 1 <= row <= 4 and 1 <= col <= 4:
                if maze[row - 1][col - 1] == 1:
                    new_g = g[X] + 1

                    # Add a new state or update a cheaper path in A*
                    if Y not in g or (method == 'A*' and new_g < g[Y]):
                        g[Y] = new_g
                        f[Y] = g[Y] + h(Y)
                        parent[Y] = X
                        if Y in CLOSED:
                            CLOSED.remove(Y)
                        if Y not in OPEN:
                            OPEN.append(Y)


        if method == 'A*':

            OPEN.sort(key=f.get)
        open_values = []
        for node in OPEN:
            if method == 'A*':
                open_values.append((node, f[node]))
            else:
                open_values.append(node)
        print(iteration, X, g[X], h(X), f[X], open_values, CLOSED)

    path = []
    if X == goal:
        while X is not None:
            path.insert(0, X)
            X = parent[X]
        print('Path:', path)
        print('Cost:', len(path) - 1)
    else:
        print('No solution')

    print('Selected nodes:', iteration)
    print('Expanded nodes:', len(CLOSED))
    return path, CLOSED, iteration


path_a, closed_a, count_a = search('A*')
path_b, closed_b, count_b = search('BFS')


print("\nMouse movement (A*):")
visited = []

for step in range(len(path_a)):
    mouse = path_a[step]
    print("\nStep", step, "- mouse at", mouse)

    for row in range(1, 5):
        line = ""
        for col in range(1, 5):
            X = (row, col)

            if X == mouse:
                symbol = "M"
            elif maze[row - 1][col - 1] == 0:
                symbol = "#"
            elif X == goal:
                symbol = "G"
            elif X == start:
                symbol = "S"
            elif X in visited:
                symbol = "*"
            else:
                symbol = "."

            line = line + symbol + " "
        print(line)

    visited.append(mouse)

if len(path_a) > 0:
    print("\nCheese found in", len(path_a) - 1, "moves!")

print("\nComparison:")
print("A* selected nodes:", count_a)
print("BFS selected nodes:", count_b)
