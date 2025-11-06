import pygame
import random
import numpy as np
import pickle
import os

pygame.init()

WIDTH, HEIGHT = 1200, 750
window = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Pong - Q-Learning AI")

FPS = 30
clock = pygame.time.Clock()


class QLearningAgent:

    def __init__(self, learning_rate=0.6, discount_factor=0.95, exploration_rate=0.5):
        self.q_table = {}
        self.alpha = learning_rate
        self.gamma = discount_factor
        self.epsilon = exploration_rate
        self.epsilon_min = 0.08
        self.epsilon_decay = 0.996

        self.total_reward = 0
        self.games_played = 0
        self.wins = 0
        self.losses = 0
        self.episode_rewards = []

    def discretize_state(self, paddle_y, ball_x, ball_y, ball_dir_x, ball_dir_y):
        paddle_zone = min(4, max(0, int(paddle_y / (HEIGHT / 5))))

        ball_y_zone = min(4, max(0, int(ball_y / (HEIGHT / 5))))

        if ball_x < WIDTH / 2:
            ball_x_zone = 0
        else:
            ball_x_zone = 1

        ball_moving_to_ai = 1 if ball_dir_x > 0 else 0

        if paddle_y < ball_y - 50:
            relative_pos = 0
        elif paddle_y < ball_y - 20:
            relative_pos = 1
        elif paddle_y > ball_y + 50:
            relative_pos = 3
        elif paddle_y > ball_y + 20:
            relative_pos = 4
        else:
            relative_pos = 2

        return (paddle_zone, ball_x_zone, ball_y_zone, ball_moving_to_ai, relative_pos)

    def choose_action(self, state, training_mode=True):
        if state not in self.q_table:
            self.q_table[state] = np.array([0.5, 0.5, -0.5])

        if training_mode and random.random() < self.epsilon:
            return random.choices([0, 1, 2], weights=[0.48, 0.48, 0.04])[0]
        else:
            return int(np.argmax(self.q_table[state]))

    def learn(self, state, action, reward, next_state):
        if state not in self.q_table:
            self.q_table[state] = np.array([0.5, 0.5, -0.5])
        if next_state not in self.q_table:
            self.q_table[next_state] = np.array([0.5, 0.5, -0.5])

        current_q = self.q_table[state][action]
        max_future_q = np.max(self.q_table[next_state])
        new_q = current_q + self.alpha * (reward + self.gamma * max_future_q - current_q)

        new_q = np.clip(new_q, -200, 200)

        self.q_table[state][action] = new_q
        self.total_reward += reward

    def decay_epsilon(self):
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save(self, filename="q_learning_pong.pkl"):
        try:
            data = {
                'q_table': self.q_table,
                'games_played': self.games_played,
                'wins': self.wins,
                'losses': self.losses,
                'total_reward': self.total_reward,
                'epsilon': self.epsilon
            }
            with open(filename, 'wb') as f:
                pickle.dump(data, f)
            print(f"\n AI saved!")
            print(f"   Learned states: {len(self.q_table)}")
            print(f"   Total games: {self.games_played}")
            print(f"   Win rate: %{int(self.wins / max(1, self.games_played) * 100)}")
            print(f"   Exploration rate: %{int(self.epsilon * 100)}")
            return True
        except Exception as e:
            print(f"Save error: {e}")
            return False

    def load(self, filename="q_learning_pong.pkl"):
        try:
            if os.path.exists(filename):
                with open(filename, 'rb') as f:
                    data = pickle.load(f)
                self.q_table = data['q_table']
                self.games_played = data.get('games_played', 0)
                self.wins = data.get('wins', 0)
                self.losses = data.get('losses', 0)
                self.total_reward = data.get('total_reward', 0)
                self.epsilon = data.get('epsilon', 0.1)

                print(f"\n AI loaded!")
                print(f"   Learned states: {len(self.q_table)}")
                print(f"   History: {self.games_played} games")
                print(f"   Success: %{int(self.wins / max(1, self.games_played) * 100)} win")
                return True
            return False
        except Exception as e:
            print(f"Load error: {e}")
            return False


class Game():
    def __init__(self, player1, player2, ball_group, agent, training_mode=False):
        self.player1 = player1
        self.player2 = player2
        self.ball_group = ball_group
        self.agent = agent
        self.training_mode = training_mode

        try:
            self.background = pygame.image.load("background.jpg")
        except:
            self.background = pygame.Surface((WIDTH, HEIGHT))
            self.background.fill((20, 50, 30))

        try:
            self.game_over_screen = pygame.image.load("game_over.jpg")
        except:
            self.game_over_screen = pygame.Surface((WIDTH, HEIGHT))
            self.game_over_screen.fill((50, 20, 20))

        self.player1_score = 0
        self.player2_score = 0
        self.timer = 30
        self.fps_count = 0
        self.current_reward = 0
        self.total_game_reward = 0

        try:
            self.game_font = pygame.font.Font("game_font.ttf", 40)
            self.small_font = pygame.font.Font("game_font.ttf", 25)
        except:
            self.game_font = pygame.font.Font(None, 40)
            self.small_font = pygame.font.Font(None, 25)

        try:
            self.wall_sound = pygame.mixer.Sound("score_lost.wav")
            self.hit_sound = pygame.mixer.Sound("hit.wav")
            pygame.mixer.music.load("game_music.wav")
            pygame.mixer.music.play(-1)
        except:
            self.wall_sound = None
            self.hit_sound = None

    def update(self):
        self.fps_count += 1
        if self.fps_count == FPS:
            self.timer -= 1
            self.fps_count = 0
            if self.timer <= 0:
                self.finish()
                return 0

        reward = 0
        reward += self.check_collision()
        reward += self.check_score()
        reward += self.calculate_position_reward()

        self.current_reward = reward
        self.total_game_reward += reward
        return reward

    def calculate_position_reward(self):
        reward = 0
        for ball in self.ball_group.sprites():
            if ball.dirx > 0 and ball.rect.centerx > WIDTH / 2:
                distance = abs(self.player2.rect.centery - ball.rect.centery)

                if distance < 30:
                    reward += 2.0
                elif distance < 60:
                    reward += 1.0
                elif distance < 100:
                    reward += 0.3
                elif distance < 150:
                    reward -= 0.2
                else:
                    reward -= 0.5

                if ball.rect.centerx > WIDTH - 200:
                    if distance < 40:
                        reward += 3.0
                    elif distance > 100:
                        reward -= 2.0

        return reward

    def draw(self):
        window.blit(self.background, (0, 0))

        for i in range(0, HEIGHT, 30):
            pygame.draw.rect(window, (100, 100, 100), (WIDTH // 2 - 2, i, 4, 15))

        black = (0, 0, 0)

        score1 = self.game_font.render(str(self.player1_score), True, black)
        score1_rect = score1.get_rect()
        score1_rect.topright = (WIDTH // 2 - 50, 30)

        score2 = self.game_font.render(str(self.player2_score), True, black)
        score2_rect = score2.get_rect()
        score2_rect.topleft = (WIDTH // 2 + 50, 30)

        timer_text = self.small_font.render(f"Time: {self.timer}", True, black)
        timer_rect = timer_text.get_rect()
        timer_rect.midtop = (WIDTH // 2, 90)

        window.blit(score1, score1_rect)
        window.blit(score2, score2_rect)
        window.blit(timer_text, timer_rect)

        p1_label = self.small_font.render("PLAYER", True, (100, 150, 255))
        window.blit(p1_label, (30, 20))

        ai_label = self.small_font.render("AI", True, (255, 100, 100))
        window.blit(ai_label, (WIDTH - 70, 20))

        if self.training_mode:
            info_bg = pygame.Surface((420, 200))
            info_bg.fill((0, 0, 0))
            info_bg.set_alpha(180)
            window.blit(info_bg, (10, HEIGHT - 210))

            train_text = self.small_font.render("TRAINING MODE", True, (255, 255, 0))
            window.blit(train_text, (20, HEIGHT - 200))

            games_text = self.small_font.render(f"Game: {self.agent.games_played}", True, (255, 255, 255))
            window.blit(games_text, (20, HEIGHT - 170))

            states_text = self.small_font.render(f"Learned: {len(self.agent.q_table)} states", True, (255, 255, 255))
            window.blit(states_text, (20, HEIGHT - 140))

            reward_text = self.small_font.render(f"Current Reward: {self.current_reward:.1f}", True, (255, 255, 255))
            window.blit(reward_text, (20, HEIGHT - 110))

            total_text = self.small_font.render(f"Total Reward: {self.total_game_reward:.0f}", True, (200, 200, 200))
            window.blit(total_text, (20, HEIGHT - 80))

            explore_text = self.small_font.render(f"Explore: %{int(self.agent.epsilon * 100)}", True, (200, 200, 200))
            window.blit(explore_text, (20, HEIGHT - 50))

            if self.agent.games_played > 0:
                winrate = int(self.agent.wins / self.agent.games_played * 100)
                wr_text = self.small_font.render(f"Win Rate: %{winrate}", True, (100, 255, 100))
                window.blit(wr_text, (20, HEIGHT - 20))

    def check_collision(self):
        reward = 0

        if pygame.sprite.spritecollide(self.player1, self.ball_group, False):
            if self.hit_sound and not self.training_mode:
                self.hit_sound.play()
            for ball in self.ball_group.sprites():
                if ball.dirx < 0:
                    ball.dirx *= -1
                    if ball.speed < 11:
                        ball.speed += 0.25

        if pygame.sprite.spritecollide(self.player2, self.ball_group, False):
            if self.hit_sound and not self.training_mode:
                self.hit_sound.play()
            for ball in self.ball_group.sprites():
                if ball.dirx > 0:
                    ball.dirx *= -1
                    if ball.speed < 11:
                        ball.speed += 0.25

                    distance = abs(self.player2.rect.centery - ball.rect.centery)
                    if distance < 20:
                        reward = 50
                    elif distance < 40:
                        reward = 35
                    else:
                        reward = 20

        return reward

    def check_score(self):
        reward = 0
        for ball in self.ball_group.sprites():
            if ball.rect.left <= 0:
                if self.wall_sound and not self.training_mode:
                    self.wall_sound.play()
                self.player2_score += 1
                ball.reset()
                reward = 150

            elif ball.rect.right >= WIDTH:
                if self.wall_sound and not self.training_mode:
                    self.wall_sound.play()
                self.player1_score += 1
                ball.reset()
                reward = -150

        return reward

    def finish(self):
        global running

        self.agent.games_played += 1
        if self.player2_score > self.player1_score:
            self.agent.wins += 1
        elif self.player1_score > self.player2_score:
            self.agent.losses += 1

        self.agent.decay_epsilon()

        if self.training_mode:
            if self.agent.games_played % 10 == 0:
                winrate = int(self.agent.wins / self.agent.games_played * 100)
                print(
                    f"Game {self.agent.games_played} | Win Rate: %{winrate} | Explore: %{int(self.agent.epsilon * 100)} | States: {len(self.agent.q_table)}")

            if self.agent.games_played % 30 == 0:
                self.agent.save()

            self.reset_game()
            return

        finished = True
        while finished:
            window.blit(self.game_over_screen, (0, 0))

            black = (0, 0, 0)

            if self.player1_score > self.player2_score:
                result_text = "YOU WIN!"
                color = (100, 255, 100)
            elif self.player2_score > self.player1_score:
                result_text = "AI WINS!"
                color = (255, 100, 100)
            else:
                result_text = "IT'S A TIE!"
                color = (255, 255, 100)

            result = self.game_font.render(result_text, True, color)
            result_rect = result.get_rect()
            result_rect.center = (WIDTH // 2, HEIGHT // 2 - 80)

            score_text = self.small_font.render(f"{self.player1_score} - {self.player2_score}", True, black)
            score_rect = score_text.get_rect()
            score_rect.center = (WIDTH // 2, HEIGHT // 2 - 30)

            enter_text = self.small_font.render("ENTER: Play Again", True, black)
            enter_rect = enter_text.get_rect()
            enter_rect.center = (WIDTH // 2, HEIGHT // 2 + 40)

            train_text = self.small_font.render("T: Training Mode", True, black)
            train_rect = train_text.get_rect()
            train_rect.center = (WIDTH // 2, HEIGHT // 2 + 80)

            save_text = self.small_font.render("S: Save | L: Load", True, black)
            save_rect = save_text.get_rect()
            save_rect.center = (WIDTH // 2, HEIGHT // 2 + 120)

            esc_text = self.small_font.render("ESC: Exit", True, black)
            esc_rect = esc_text.get_rect()
            esc_rect.center = (WIDTH // 2, HEIGHT // 2 + 160)

            window.blit(result, result_rect)
            window.blit(score_text, score_rect)
            window.blit(enter_text, enter_rect)
            window.blit(train_text, train_rect)
            window.blit(save_text, save_rect)
            window.blit(esc_text, esc_rect)

            pygame.display.update()

            for event in pygame.event.get():
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_RETURN:
                        self.reset_game()
                        finished = False
                    elif event.key == pygame.K_t:
                        self.training_mode = not self.training_mode
                        self.reset_game()
                        finished = False
                        print(f"\n{'=' * 60}")
                        print(f"Training mode: {'ON' if self.training_mode else 'OFF'}")
                        if self.training_mode:
                            print("AI is now playing and learning automatically...")
                            print("You will receive a report every 10 games.")
                            print("Automatic save will occur every 30 games.")
                        print(f"{'=' * 60}\n")
                    elif event.key == pygame.K_s:
                        self.agent.save()
                    elif event.key == pygame.K_l:
                        self.agent.load()
                    elif event.key == pygame.K_ESCAPE:
                        finished = False
                        running = False
                if event.type == pygame.QUIT:
                    finished = False
                    running = False

    def reset_game(self):
        self.player1_score = 0
        self.player2_score = 0
        self.timer = 30
        self.total_game_reward = 0
        self.player1.rect.centery = HEIGHT // 2
        self.player2.rect.centery = HEIGHT // 2
        for ball in self.ball_group.sprites():
            ball.reset()


class Player1(pygame.sprite.Sprite):
    def __init__(self):
        super().__init__()
        try:
            self.image = pygame.image.load("player1.png")
        except:
            self.image = pygame.Surface((20, 100))
            self.image.fill((0, 100, 255))

        self.rect = self.image.get_rect()
        self.rect.x = 30
        self.rect.centery = HEIGHT // 2
        self.speed = 8

    def update(self):
        keys = pygame.key.get_pressed()
        if keys[pygame.K_w] and self.rect.top > 0:
            self.rect.y -= self.speed
        elif keys[pygame.K_s] and self.rect.bottom < HEIGHT:
            self.rect.y += self.speed


class Player2_QLearning(pygame.sprite.Sprite):
    def __init__(self, agent):
        super().__init__()
        try:
            self.image = pygame.image.load("player2.png")
        except:
            self.image = pygame.Surface((20, 100))
            self.image.fill((255, 100, 0))

        self.rect = self.image.get_rect()
        self.rect.x = WIDTH - 50
        self.rect.centery = HEIGHT // 2
        self.speed = 8
        self.agent = agent

        self.last_state = None
        self.last_action = None
        self.action_cooldown = 0

    def update(self, ball_group, training_mode=False):
        if self.action_cooldown > 0:
            self.action_cooldown -= 1

        for ball in ball_group.sprites():
            state = self.agent.discretize_state(
                self.rect.centery,
                ball.rect.centerx,
                ball.rect.centery,
                ball.dirx,
                ball.diry
            )

            if self.action_cooldown == 0:
                action = self.agent.choose_action(state, training_mode)
                self.action_cooldown = 2
            else:
                action = self.last_action if self.last_action is not None else 2

            if action == 0 and self.rect.top > 0:
                self.rect.y -= self.speed
            elif action == 1 and self.rect.bottom < HEIGHT:
                self.rect.y += self.speed

            return state, action


class Ball(pygame.sprite.Sprite):
    def __init__(self, x, y):
        super().__init__()
        try:
            self.image = pygame.image.load("ball.png")
        except:
            self.image = pygame.Surface((20, 20))
            self.image.fill((255, 255, 255))
            pygame.draw.circle(self.image, (255, 255, 0), (10, 10), 10)

        self.rect = self.image.get_rect()
        self.rect.centerx = x
        self.rect.centery = y

        self.dirx = random.choice([-1, 1])
        self.diry = random.choice([-0.8, -0.5, 0.5, 0.8])
        self.speed = 7

    def update(self):
        self.rect.centerx += int(self.speed * self.dirx)
        self.rect.centery += int(self.speed * self.diry)

        if self.rect.top <= 0 or self.rect.bottom >= HEIGHT:
            self.diry *= -1

    def reset(self):
        self.rect.centerx = WIDTH // 2
        self.rect.centery = HEIGHT // 2 + random.randint(-150, 150)
        self.dirx = random.choice([-1, 1])
        self.diry = random.choice([-0.8, -0.5, 0.5, 0.8])
        self.speed = 7


print("\nControls:")
print("   W/S     : Player movement")
print("   T       : Toggle training mode")
print("   S       : Save AI")
print("   L       : Load saved AI")
print("   ENTER   : Restart")
print("   ESC     : Exit")
print("\nRecommended Training Process:")
print("   1. Press 'T' to enable training mode")
print("   2. The AI plays automatically (100-200 games recommended)")
print("   3. A report is printed to the console every 10 games")
print("   4. Save with 'S'")
print("   5. Press 'T' to switch to normal mode and play!")


agent = QLearningAgent(
    learning_rate=0.6,
    discount_factor=0.95,
    exploration_rate=0.5
)

agent.load()

player1 = Player1()
player2 = Player2_QLearning(agent)
ball = Ball(WIDTH // 2, HEIGHT // 2)

player1_group = pygame.sprite.Group(player1)
player2_group = pygame.sprite.Group(player2)
ball_group = pygame.sprite.Group(ball)

training_mode = False
game = Game(player1, player2, ball_group, agent, training_mode)
running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_t:
                game.training_mode = not game.training_mode
                print(f"\n{'=' * 60}")
                print(f"Training mode: {'ON' if game.training_mode else 'OFF'}")
                if game.training_mode:
                    print("AI is playing and learning automatically...")
                    print("Follow the console, you will get a report every 10 games.")
                print(f"{'=' * 60}\n")
            elif event.key == pygame.K_s:
                agent.save()
            elif event.key == pygame.K_l:
                agent.load()

    player1.update()
    state, action = player2.update(ball_group, game.training_mode)

    reward = game.update()

    if game.training_mode and player2.last_state is not None:
        agent.learn(player2.last_state, player2.last_action, reward, state)

    player2.last_state = state
    player2.last_action = action

    game.draw()
    player1_group.draw(window)
    player2_group.draw(window)
    ball_group.update()
    ball_group.draw(window)

    pygame.display.update()

    if game.training_mode:
        clock.tick(60)
    else:
        clock.tick(FPS)

if len(agent.q_table) > 30:
    agent.save()
    print("\n AI saved automatically on exit!")

pygame.quit()
print("\n" + "=" * 60)
print("   Game closed. Good luck!")
print("=" * 60 + "\n")