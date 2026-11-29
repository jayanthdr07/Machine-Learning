require(foreign)
require(MASS)

mydata <- read.csv("http://www.ats.ucla.edu/stat/data/binary.csv")
head(mydata)
str(mydata)
summary(mydata)

mydata$rank <- factor(mydata$rank)

logit_model <- glm(admit ~ gre + gpa + rank, data = mydata, family = "binomial")
summary(logit_model)


exp(coef(logit_model))


exp(confint(logit_model)