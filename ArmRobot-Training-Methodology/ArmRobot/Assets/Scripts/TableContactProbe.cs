using System.Collections.Generic;
using UnityEngine;

public class TableContactProbe : MonoBehaviour
{
    [SerializeField] private Transform robotRoot;
    [SerializeField, Min(0f)] private float maxContactSeparation = 0.0005f;

    private readonly HashSet<Collider> touchingColliders = new HashSet<Collider>();
    private bool robotContactStarted;

    public bool ConsumeRobotContact()
    {
        bool contactStarted = robotContactStarted;
        robotContactStarted = false;
        return contactStarted;
    }

    private void OnCollisionEnter(Collision collision)
    {
        UpdateContact(collision);
    }

    private void OnCollisionStay(Collision collision)
    {
        UpdateContact(collision);
    }

    private void OnCollisionExit(Collision collision)
    {
        touchingColliders.Remove(collision.collider);
    }

    private void OnDisable()
    {
        touchingColliders.Clear();
        robotContactStarted = false;
    }

    private void UpdateContact(Collision collision)
    {
        Collider otherCollider = collision.collider;
        Transform hitTransform = otherCollider.transform;

        if (robotRoot == null ||
            hitTransform == robotRoot ||
            !hitTransform.IsChildOf(robotRoot))
        {
            return;
        }

        for (int i = 0; i < collision.contactCount; i++)
        {
            float separation = collision.GetContact(i).separation;
            if (separation > maxContactSeparation)
                continue;

            if (touchingColliders.Add(otherCollider))
            {
                robotContactStarted = true;
                Debug.Log($"Table collision: {otherCollider.name} (separation: {separation * 1000f:F2} mm)", this);
            }

            return;
        }

        touchingColliders.Remove(otherCollider);
    }
}
