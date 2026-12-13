using UnityEngine;

public class FingerContactProbe : MonoBehaviour
{
    [SerializeField] private Rigidbody cubeBody;
    [SerializeField] private bool innerFaceOnPositiveZ;
    [SerializeField] private FingerContactProbe otherFinger;

    [Header("Contact tolerances")]
    [SerializeField, Min(0f)] private float maxContactSeparation = 0.0015f;
    [SerializeField, Min(0f)] private float minNormalContactForce;
    [SerializeField, Range(0f, 45f)] private float fingerNormalTolerance = 35f;
    [SerializeField, Range(0f, 45f)] private float cubeNormalTolerance = 25f;

    private BoxCollider fingerCollider;
    private BoxCollider cubeCollider;
    [SerializeField] private bool allowBothLateralAxes;

    private const int PositiveX = 1;
    private const int NegativeX = 2;
    private const int PositiveZ = 4;
    private const int NegativeZ = 8;
    private int cubeFaces;
    private double contactTime = double.NegativeInfinity;
    private bool hadBothContacts;

    private void Awake()
    {
        fingerCollider = GetComponent<BoxCollider>();
        if (cubeBody != null)
            cubeCollider = cubeBody.GetComponent<BoxCollider>();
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
        if (collision.collider == cubeCollider)
            ClearContact();
    }

    private void UpdateContact(Collision collision)
    {
        if (cubeCollider == null || collision.collider != cubeCollider)
            return;

        ClearContact();
        int innerDirection = innerFaceOnPositiveZ ? 1 : -1;
        Vector3 innerNormal = transform.forward * innerDirection;
        Transform cubeTransform = cubeCollider.transform;
        float minFingerNormalAlignment = Mathf.Cos(fingerNormalTolerance * Mathf.Deg2Rad);
        float minCubeNormalAlignment = Mathf.Cos(cubeNormalTolerance * Mathf.Deg2Rad);
        float minNormalImpulse = minNormalContactForce * Time.fixedDeltaTime;

        for (int i = 0; i < collision.contactCount; i++)
        {
            ContactPoint contact = collision.GetContact(i);
            if (contact.thisCollider != fingerCollider || contact.otherCollider != cubeCollider
                || contact.separation > maxContactSeparation
                || Mathf.Abs(Vector3.Dot(contact.impulse, contact.normal)) < minNormalImpulse)
                continue;

            // Unity's contact point can shift under compression. Use the inward half
            // of the finger together with the normal to identify the gripping surface.
            float fingerZ = transform.InverseTransformPoint(contact.point).z - fingerCollider.center.z;
            if (fingerZ * innerDirection < 0f
                || Mathf.Abs(Vector3.Dot(contact.normal, innerNormal)) < minFingerNormalAlignment)
                continue;

            Vector3 localPoint = cubeTransform.InverseTransformPoint(contact.point) - cubeCollider.center;
            cubeFaces |= MatchFace(contact.normal, innerNormal, cubeTransform.right,
                localPoint.x >= 0f, PositiveX, NegativeX, minCubeNormalAlignment);
            if (allowBothLateralAxes)
                cubeFaces |= MatchFace(contact.normal, innerNormal, cubeTransform.forward,
                    localPoint.z >= 0f, PositiveZ, NegativeZ, minCubeNormalAlignment);
        }

        if (cubeFaces != 0)
            contactTime = Time.fixedTimeAsDouble;
    }

    private static int MatchFace(Vector3 contactNormal, Vector3 innerNormal, Vector3 axis,
        bool positive, int positiveFace, int negativeFace, float minAlignment)
    {
        Vector3 outwardNormal = positive ? axis : -axis;
        if (Mathf.Abs(Vector3.Dot(contactNormal, outwardNormal)) < minAlignment
            || Vector3.Dot(innerNormal, outwardNormal) >= 0f)
            return 0;
        return positive ? positiveFace : negativeFace;
    }

    public float LateralAlignment(Vector3 gripAxis, Transform target)
    {
        float xAlignment = Mathf.Abs(Vector3.Dot(gripAxis, target.right));
        return allowBothLateralAxes
            ? Mathf.Max(xAlignment, Mathf.Abs(Vector3.Dot(gripAxis, target.forward)))
            : xAlignment;
    }

    public bool HasOpposingContactWith(FingerContactProbe other)
    {
        // The agent reads the previous physics result before the next simulation step.
        int opposingFaces = ((cubeFaces & (PositiveX | PositiveZ)) << 1)
            | ((cubeFaces & (NegativeX | NegativeZ)) >> 1);
        return other != null && cubeCollider == other.cubeCollider
            && (opposingFaces & other.cubeFaces) != 0
            && contactTime == other.contactTime
            && Time.fixedTimeAsDouble - contactTime <= Time.fixedDeltaTime + 0.000001;
    }

    private void LateUpdate()
    {
        if (otherFinger == null)
            return;

        bool bothContacts = HasOpposingContactWith(otherFinger);
        if (bothContacts == hadBothContacts)
            return;

        Debug.Log(bothContacts
            ? "Both fingers are touching opposite sides of the cube."
            : "Bilateral finger contact was lost.", this);

        hadBothContacts = bothContacts;
    }

    private void ClearContact()
    {
        cubeFaces = 0;
        contactTime = double.NegativeInfinity;
    }

    public void ResetContactState()
    {
        ClearContact();
        hadBothContacts = false;
    }
}
