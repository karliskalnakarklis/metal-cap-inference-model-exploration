Model Part of the Operator Retraining Solution for IMD Vista



A retraining solution (MLOPS) used by the operator of the vision system.



Sequence Draft:

1. The operator starts the line
2. The first 200 caps go by (not inferenced)
3. The operator goes through those 200 cap images and sorts them: OK (images that are near perfect) or NOK (slightly or highly defective images)
4. The model is deployed for the next 200 caps
5. The operator goes through with an inferenced confidence score and confirms or denies the validity of the prediction
6. The operator repeats step 4 and 5 until a model accuracy of 99.9 percent is reached
7. The final model is saved and deployed



Requirments:



5-10 ms inference time per cap since around 1600 go by per minute



Inference happens locally on a machine with a graphics card



Questions:



Validity of transfer model method?





