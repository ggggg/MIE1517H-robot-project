using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

public enum RotationDirection { None = 0, Positive = 1, Negative = -1 };

public class ArticulationJointController : MonoBehaviour
{
    public RotationDirection rotationState = RotationDirection.None;
    public float speed = 300.0f;
    [SerializeField, Min(0f)] private float angularAcceleration;

    private ArticulationBody articulation;
    private float commandedAngularSpeed;


    // LIFE CYCLE

    void Start()
    {
        articulation = GetComponent<ArticulationBody>();
    }

    void FixedUpdate()
    {
        float requestedSpeed = (float)rotationState * speed;
        float stepDuration = Time.fixedDeltaTime;

        if (angularAcceleration > 0f)
        {
            if (commandedAngularSpeed == 0f && requestedSpeed == 0f)
                return;

            commandedAngularSpeed = Mathf.MoveTowards(
                commandedAngularSpeed, requestedSpeed, angularAcceleration * stepDuration);
        }
        else
        {
            commandedAngularSpeed = requestedSpeed;
            if (commandedAngularSpeed == 0f)
                return;
        }

        // The last braking step sets the drive target to the current angle.
        RotateTo(CurrentPrimaryAxisRotation() + commandedAngularSpeed * stepDuration);
    }

    public void ResetRotationCommand()
    {
        rotationState = RotationDirection.None;
        commandedAngularSpeed = 0f;
    }


    // MOVEMENT HELPERS

    float CurrentPrimaryAxisRotation()
    {
        float currentRotationRads = articulation.jointPosition[0];
        float currentRotation = Mathf.Rad2Deg * currentRotationRads;
        return currentRotation;
    }

    void RotateTo(float primaryAxisRotation)
    {
        var drive = articulation.xDrive;
        drive.target = primaryAxisRotation;
        articulation.xDrive = drive;
    }



}
