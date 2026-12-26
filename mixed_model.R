# Run once: install.packages("lme4")
# Keep this file and trial_level_clean.csv in the same folder.
library(lme4)
d <- read.csv("trial_level_clean.csv", encoding = "UTF-8")
d$pid  <- factor(d$participant_id)
d$item <- factor(d$trial)
yes <- function(x) as.integer(x %in% c("True", "TRUE", TRUE))
d$followed   <- yes(d$followed_ai)
d$final      <- yes(d$final_correct)
d$ai_right   <- yes(d$ai_correct)
d$expl       <- as.integer(d$explanation == "Yes")
key <- c("60 km/h","30","leaf","arteries","it's a beautiful day.","quick",
         "using a vpn and avoiding sensitive transactions","the site uses a secure connection",
         "nitrogen","kidney","some students exercise regularly","32")
norm <- function(x) { s <- tolower(trimws(as.character(x))); n <- suppressWarnings(as.numeric(s))
                      ifelse(is.na(n), s, as.character(n)) }
d$initial <- as.integer(norm(d$initial_answer) == key[d$trial])

fit <- function(title, formula, data = d) {
  m <- glmer(formula, data = data, family = binomial,
             control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5)))
  s <- summary(m)$coefficients
  cat("\n=====", title, "=====\n")
  print(round(cbind(OR = exp(s[,1]), CI_low = exp(s[,1] - 1.96*s[,2]),
                    CI_high = exp(s[,1] + 1.96*s[,2]), p = s[,4]), 4))
}

fit("Following AI when AI is WRONG", followed ~ expl + (1|pid) + (1|item), subset(d, ai_right == 0))
fit("Following AI when AI is RIGHT", followed ~ expl + (1|pid) + (1|item), subset(d, ai_right == 1))
fit("Following AI, all trials, interaction", followed ~ expl*ai_right + (1|pid) + (1|item))
fit("Final accuracy, all trials", final ~ expl + initial + (1|pid) + (1|item))
fit("Final accuracy, interaction", final ~ expl*ai_right + initial + (1|pid) + (1|item))
fit("Order effect: following", followed ~ expl + ai_right + scale(trial) + (1|pid) + (1|item))
fit("Order effect: accuracy", final ~ expl + initial + scale(trial) + (1|pid) + (1|item))

cat("\n===== Trust rating =====\n")
m1 <- lmer(trust_rating ~ expl + (1|pid) + (1|item), d, REML = FALSE)
m0 <- lmer(trust_rating ~ 1    + (1|pid) + (1|item), d, REML = FALSE)
print(summary(m1)$coefficients)
print(anova(m0, m1))
