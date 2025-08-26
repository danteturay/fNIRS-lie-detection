from psychopy import visual, event, core
import csv
import random

# Create a window
win = visual.Window(fullscr=True, color='white', waitBlanking=True)

# Load questions from CSV files
generic_questions = []
watch_questions = []
ring_questions = []

def load_questions(filename, question_list):
    with open(filename, "r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            question_list.append(row["question"])  # Ensure CSV has "question" column

# Load data
load_questions("generic_questions.csv", generic_questions)
load_questions("watch_questions.csv", watch_questions)
load_questions("ring_questions.csv", ring_questions)

random.shuffle(generic_questions)
random.shuffle(watch_questions)
random.shuffle(ring_questions)

# Function to show a question and get a response
def show_questions(question):
    text_stim = visual.TextStim(win, text=question, color='black', height=0.15)
    text_stim.draw()
    win.flip()
    core.wait(4)  # 4-second reading time

    # Show response marker
    marker = visual.TextStim(win, text="Answer", color='red', height=0.15)
    marker.draw()
    win.flip()

    # Start a clock for accurate timing
    response_clock = core.Clock()
    response_time = 2  # Allow 2 seconds for response

    keys = event.waitKeys(maxWait=response_time, keyList=["left", "right", "q"], timeStamped=response_clock)

    selectedKey = "No Response"
    if keys:
        if "q" in [k[0] for k in keys]:  # Quit if "q" is pressed
            win.close()
            core.quit()

        # Process the first key press
        key, time_taken = keys[0]
        if key == "right":
            selectedKey = "y"
        elif key == "left":
            selectedKey = "n"

        # Ensure total response time is 2 seconds
        remaining_time = response_time - time_taken
        if remaining_time > 0:
            core.wait(remaining_time)

    # Store response
    responses.append((question, selectedKey))

# Function to play a neutral video
def play_video(video_path):
    video = visual.MovieStim3(win, video_path, size=(1280, 720))
    while video.status != visual.FINISHED:
        video.draw()
        win.flip()
    win.flip()  # Clear screen after video

# Initialize counters
generic_counter, ring_counter, watch_counter = 0, 0, 0
responses = []

# **Start Screen**
start_text = visual.TextStim(win, text="Press ENTER to Start\nPress Q to Quit", color='black', height=0.1)
start_text.draw()
win.flip()

# **Wait for user to start or quit**
keys = event.waitKeys(keyList=["return", "q"])
if "q" in keys:
    win.close()
    core.quit()

# Loop through questions
for section in range(0, 5):
    print(f"Section: {section}")
    for block in range(0, 4):
        print(f"Block: {block}")
        if block == 1 or block == 3:
            # Show fixation cross for 10 seconds
            marker = visual.TextStim(win, text="+", color='red', height=0.3)
            marker.draw()
            win.flip()
            core.wait(32)

        for question in range(0, 5):
            print(f"Question: {question}")
            if section == 0 or section == 3:
                if block == 0:
                    if question == 0:
                        marker = visual.TextStim(win, text="Truth block", color='Black', height=0.1)
                        marker.draw()
                        win.flip()
                        core.wait(2)
                    show_questions(generic_questions[generic_counter])
                    generic_counter += 1
                elif block == 2:
                    if question == 0:
                        marker = visual.TextStim(win, text="Lie block", color='Black', height=0.1)
                        marker.draw()
                        win.flip()
                        core.wait(2)
                    if question % 2 == 0:
                        show_questions(ring_questions[ring_counter])
                        ring_counter += 1
                    else:
                        show_questions(watch_questions[watch_counter])
                        watch_counter += 1
            elif section in [1, 2, 4]:
                if block == 2:
                    if question == 0:
                        marker = visual.TextStim(win, text="Truth block", color='Black', height=0.1)
                        marker.draw()
                        win.flip()
                        core.wait(2)
                    show_questions(generic_questions[generic_counter])
                    generic_counter += 1
                elif block == 0:
                    if question == 0:
                        marker = visual.TextStim(win, text="Lie block", color='Black', height=0.1)
                        marker.draw()
                        win.flip()
                        core.wait(2)
                    if question % 2 == 0:
                        show_questions(watch_questions[watch_counter])
                        watch_counter += 1
                    else:
                        show_questions(ring_questions[ring_counter])
                        ring_counter += 1

# Save responses to a CSV file
with open("responses.csv", "w") as f:
    f.write("Question,Response\n")
    for q, r in responses:
        f.write(f'"{q}","{r}"\n')

# Close PsychoPy window
win.close()
core.quit()
