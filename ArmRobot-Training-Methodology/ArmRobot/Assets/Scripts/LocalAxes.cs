using UnityEngine;

public class LocalAxes : MonoBehaviour
{
    [SerializeField] private float length = 0.12f;

    private void Update()
    {
        Vector3 origin = transform.position;

        Debug.DrawRay(origin, transform.right * length, Color.red, 0f, false);
        Debug.DrawRay(origin, transform.up * length, Color.green, 0f, false);
        Debug.DrawRay(origin, transform.forward * length, Color.blue, 0f, false);
    }
}